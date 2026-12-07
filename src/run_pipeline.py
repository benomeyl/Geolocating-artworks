"""
Command-line interface of the place-detection pipeline (data/filtering_logreg.py).

Commands (run from src/, or adapt the paths):

  train         Train and evaluate the hierarchical geographic model:
                    python src/run_pipeline.py train --records gold_dataset.json \\
                        --model-out results/model_hierarchical.joblib
  audit-labels  Export the hierarchical label of every candidate, without training.
  predict       Apply a trained model to new, unannotated artworks:
                    python src/run_pipeline.py predict --records artworks.json \\
                        --model-in model.joblib --output predictions.json
  train-legacy  Reproduce the older classifier trained on fuzzy name labels.

Input JSON files are either a list of {"artwork": {...}, "annotations": {...}}
records or a {"unique_artworks": [...]} envelope; "annotations" is optional
for predict.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from api.aic import enrich_records_from_dump
from geolocation.gazetter import NominatimClient, geocode_candidates
from geolocation.wikidata import WikidataClient
from data.filtering_logreg import (
    TRAIN_ONLY_STRATA,
    extract_all_candidates,
    build_training_table,
    build_geographic_label_table,
    evaluate_hierarchical_grouped_cv,
    evaluate_repeated_grouped_cv,
    model_uses_llm,
    model_uses_llm_candidates,
    model_uses_nli,
    train_hierarchical_model,
    predict_with_hierarchical_model,
    wilson_interval,
    train_logistic_model,
    predict_with_model,
    evaluate_binary_predictions,
    evaluate_place_identity,
)
from data.llm_places import LocalLlm
from data.nli import DEFAULT_NLI_CACHE, NliScorer

# Local LLM read by the hybrid models (data/llm_places.py, served by Ollama).
DEFAULT_LLM_MODEL = "gemma3:4b"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_records(path):
    """Load a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_artwork_records(path, aic_dump_dir=None):
    """Load the artwork records of a JSON file and enrich AIC records from the dump."""
    payload = load_records(path)
    records = payload.get("unique_artworks", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("The input JSON must contain a list of artwork records.")
    print(f"[info] {len(records)} œuvres chargées depuis {path}.")
    print(f"[info] {enrich_records_from_dump(records, aic_dump_dir)} œuvres enrichies depuis le dump AIC.")
    return records


def file_sha256(path):
    """SHA-256 of a file, recorded in model metadata to trace the training data."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ner_pipeline():
    """Load the multilingual NER pipeline shared by every command (on the GPU if CUDA is available)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

    model_name = "Babelscape/wikineural-multilingual-ner"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    # No truncation=/max_length= here: recent transformers versions reject them
    # (TypeError) and the pipeline already truncates to
    # tokenizer.model_max_length. To force a shorter limit, set
    # tokenizer.model_max_length before building the pipeline.
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        # "first" labels each word from its first sub-token; "simple" split
        # words into fragments ("##kirche", "sonnen").
        aggregation_strategy="first",
        device=0 if torch.cuda.is_available() else -1,
    )


def make_nominatim_client(args):
    """Build the Nominatim client from the geocoder command-line options.

    With --wikidata, a WikidataClient is attached to it: resolve_artwork_places
    then searches Wikidata labels and aliases for precise places that
    Nominatim does not find inside the anchors' areas.
    """
    client = NominatimClient(
        endpoint=args.nominatim_url,
        reverse_endpoint=args.nominatim_reverse_url,
        user_agent=args.nominatim_user_agent,
        cache_path=args.nominatim_cache,
    )
    if getattr(args, "wikidata", False):
        client.wikidata_client = WikidataClient(cache_path=args.wikidata_cache)
    return client


@contextmanager
def open_gazetteer(path, missing_message=None):
    """Yield a connection to the GeoNames database, or None if the file is missing."""
    if not Path(path).is_file():
        if missing_message:
            print(missing_message)
        yield None
        return
    connection = sqlite3.connect(path)
    try:
        yield connection
    finally:
        connection.close()


def build_label_table(args, records, candidates_by_artwork, nominatim_client, nli_scorer=None):
    """Geocode and label the candidates of annotated records (train and audit-labels)."""
    missing_message = f"[avertissement] Gazetteer introuvable: {args.gazetteer}." if args.no_nominatim else None
    with open_gazetteer(args.gazetteer, missing_message) as gazetteer_conn:
        return build_geographic_label_table(
            records,
            candidates_by_artwork,
            gazetteer_conn=gazetteer_conn,
            nominatim_client=nominatim_client,
            exact_tolerance_km=args.exact_tolerance_km,
            neighborhood_tolerance_km=args.neighborhood_tolerance_km,
            city_tolerance_km=args.city_tolerance_km,
            nli_scorer=nli_scorer,
        )


def _format_optional(value):
    """Format a metric that may be missing."""
    return f"{value:.3f}" if value is not None else "n/a"


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

# Precision a level must reach over the repeated outer partitions to be
# published (rule D). It is separate from the target used to tune the
# thresholds (GEOGRAPHIC_TARGET_PRECISION, 0.90 + margin): the thresholds
# stay strict, but a level measured at 0.85 is still published, each
# prediction carrying the measured precision of its level (decision
# "confidence"). Chosen on 2026-12-03 with the supervisor: 0.80.
PUBLICATION_PRECISION = 0.80


def level_runs(level, repeated):
    """Per-partition counts of one level: the artworks it publishes (`decisions_by_level`).

    Older validations only have `metrics_by_level`, which counts every
    candidate crossing the level's threshold, even when the artwork is
    finally published at another level or by another candidate.
    """
    return [
        (run.get("decisions_by_level") or run["metrics_by_level"])[level] for run in repeated["runs"]
    ]


def repeated_level_summary(level, repeated):
    """Precision of one level over the repeated partitions: mean, pooled, Wilson interval, volume."""
    level_runs_ = level_runs(level, repeated)
    basis = "published_decisions" if repeated["runs"] and "decisions_by_level" in repeated["runs"][0] else "candidates"
    precisions = [level_run["precision"] for level_run in level_runs_ if level_run["precision"] is not None]
    predictions = sum(level_run["predictions"] for level_run in level_runs_)
    true_positives = sum(level_run["true_positives"] for level_run in level_runs_)
    return {
        "basis": basis,
        "partitions": len(level_runs_),
        "partitions_with_predictions": len(precisions),
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "pooled_precision": true_positives / predictions if predictions else None,
        "pooled_precision_interval": wilson_interval(true_positives, predictions),
        "predictions_per_partition": predictions / len(level_runs_),
        "false_positives_per_partition": (predictions - true_positives) / len(level_runs_),
    }


def _repeated_level_is_deployable(level, target, repeated, minimum_predictions, worst_case_margin):
    """Rule D: mean precision over the repeated partitions >= target, and the
    lower 95 % Wilson bound of the precision pooled over all partitions >= target - margin.

    The pooled bound replaced "every partition >= target - margin" on
    2026-11-18: the minimum over partitions drops mechanically as partitions
    are added (with 20, one partition at 0.842 rejected a country level at
    0.915 over 1272 predictions), while the Wilson bound tightens as the
    evidence grows.
    """
    summary = repeated_level_summary(level, repeated)
    lower_bound = summary["pooled_precision_interval"][0]
    return (
        summary["partitions_with_predictions"] == summary["partitions"]
        and summary["predictions_per_partition"] >= minimum_predictions
        and summary["mean_precision"] >= target
        and lower_bound >= target - worst_case_margin
    )


def deployable_levels(
    model,
    nested_metrics,
    minimum_prediction_groups,
    minimum_predictions,
    repeated=None,
    worst_case_margin=0.05,
    publication_precision=None,
):
    """Copy outer-CV metrics into each level and return the levels that can be deployed.

    With `repeated` (evaluate_repeated_grouped_cv), rule D: a level is
    deployable when it is active, its precision averaged over the shuffled
    partitions reaches its target, the lower Wilson bound of its precision
    pooled over all partitions stays above target - `worst_case_margin` and
    it predicts on every partition. Without it, the
    precision of the single fixed partition must reach the target with enough
    predictions and prediction groups.

    The target is `publication_precision` when given (PUBLICATION_PRECISION
    for `train`), otherwise the level's threshold-tuning target. The repeated
    summary of each level is stored in `repeated_cv_summary`: predictions use
    it as their confidence.
    """
    levels = []
    for level, level_model in model["levels"].items():
        outer = nested_metrics["metrics_by_level"][level]
        level_model["outer_cv_precision"] = outer["precision"]
        level_model["outer_cv_recall"] = outer["recall"]
        level_model["outer_cv_prediction_groups"] = outer["prediction_groups"]
        level_model["outer_cv_predictions"] = outer["predictions"]
        level_model["outer_cv_false_positives"] = outer["false_positives"]
        level_model["outer_cv_precision_interval"] = wilson_interval(outer["true_positives"], outer["predictions"])
        target = level_model["target_precision"] if publication_precision is None else publication_precision
        level_model["publication_precision"] = target
        if repeated is not None:
            level_model["repeated_cv_summary"] = repeated_level_summary(level, repeated)
            if level_model["status"] == "active" and _repeated_level_is_deployable(
                level, target, repeated, minimum_predictions, worst_case_margin
            ):
                levels.append(level)
            continue
        if (
            level_model["status"] == "active"
            and outer["precision"] is not None
            and outer["precision"] >= target
            and outer["prediction_groups"] >= minimum_prediction_groups
            and outer["predictions"] >= minimum_predictions
        ):
            levels.append(level)
    return levels


def deployment_rule_text(repeated, publication_precision):
    """Human-readable deployment rule stored in the model."""
    target = f"{publication_precision:.2f}" if publication_precision is not None else "the tuning target"
    if repeated is None:
        return f"fixed-partition precision >= {target}"
    return f"mean precision over shuffled partitions >= {target} and pooled Wilson lower bound >= {target} - 0.05"


def print_training_report(model, nested_metrics, minimum_work_recall):
    """Print thresholds, tuning metrics, deployability and outer-CV metrics."""
    print("\n=== Seuils par niveau (précision empirique OOF) ===")
    for level in model["specificity_order"]:
        level_model = model["levels"][level]
        if level_model["status"] == "active":
            print(
                f"  {level:<16s} seuil={level_model['threshold']:.3f} "
                f"précision OOF={level_model['oof_precision']:.3f} "
                f"rappel OOF={level_model['oof_recall']:.3f} "
                f"support={level_model['oof_support']} "
                f"groupes+={level_model['positive_groups']}"
            )
        else:
            print(
                f"  {level:<16s} abstention: {level_model['status']} "
                f"(groupes+={level_model.get('positive_groups', 0)})"
            )

    work_metrics = model["threshold_tuning_work_metrics"]
    print("\n=== Décision hiérarchique par œuvre (OOF de réglage, indicatif) ===")
    print(
        f"  précision={work_metrics['precision']:.3f} "
        f"rappel={work_metrics['recall']:.3f} "
        f"FP={work_metrics['false_positives']} "
        f"FN={work_metrics['false_negatives']} "
        f"lieux mal prédits={work_metrics['mislocated_count']}"
    )
    print(f"  rappel minimal {minimum_work_recall:.2f} atteint: {model['minimum_work_recall_met']}")
    print(
        "  Note: les seuils OOF sont réglés sur ces folds; ces métriques ne sont "
        "pas une estimation finale indépendante."
    )

    print("\n=== Déployabilité par niveau (validation externe) ===")
    for level in model["specificity_order"]:
        level_metrics = nested_metrics["metrics_by_level"][level]
        low, high = wilson_interval(level_metrics["true_positives"], level_metrics["predictions"])
        interval = f"[{low:.2f} – {high:.2f}]" if low is not None else ""
        print(
            f"  {level:<16s} précision={_format_optional(level_metrics['precision'])} {interval} "
            f"({level_metrics['true_positives']}/{level_metrics['predictions']}) "
            f"groupes={level_metrics['prediction_groups']} "
            f"déployé={level in model['deployable_levels']}"
        )
    print(f"[info] Niveaux activés: {model['deployable_levels'] or 'aucun (abstention)'}")

    print("\n=== Validation externe groupée par cible (estimation hors-fold) ===")
    print(
        f"  œuvres évaluées={nested_metrics['artwork_count']} "
        f"(+{nested_metrics.get('train_only_artwork_count', 0)} utilisées seulement à l'entraînement: "
        f"{', '.join(sorted(TRAIN_ONLY_STRATA))})"
    )
    true_positives, false_positives = nested_metrics["true_positives"], nested_metrics["false_positives"]
    low, high = wilson_interval(true_positives, true_positives + false_positives)
    interval = f" [{low:.2f} – {high:.2f}]" if low is not None else ""
    print(
        f"  précision={nested_metrics['precision']:.3f}{interval} "
        f"rappel={nested_metrics['recall']:.3f} "
        f"FP={nested_metrics['false_positives']} "
        f"FN={nested_metrics['false_negatives']} "
        f"lieux mal prédits={nested_metrics['mislocated_count']} "
        f"folds={nested_metrics['fold_count']}"
    )
    if nested_metrics["recall"] < minimum_work_recall:
        print(
            "[avertissement] Le rappel externe est sous le minimum demandé; "
            "les cibles de précision n'ont pas été relâchées."
        )


def _format_spread(mean_and_std, decimals=3):
    """Format a (mean, std) pair as "mean ± std"."""
    mean, std = mean_and_std
    return "n/a" if mean is None else f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def print_repeated_cv_report(repeated):
    """Print the spread of the outer-CV metrics over shuffled partitions."""
    summary = repeated["summary"]
    print(f"\n=== Validation externe répétée ({repeated['repeats']} découpages mélangés) ===")
    print(
        f"  précision={_format_spread(summary['precision'])} "
        f"rappel={_format_spread(summary['recall'])} "
        f"TP={_format_spread(summary['true_positives'], 1)} "
        f"FP={_format_spread(summary['false_positives'], 1)}"
    )
    print("  Œuvres publiées à chaque niveau (tous les niveaux qui ont un seuil):")
    for level in repeated["metrics_by_level"]:
        summary = repeated_level_summary(level, repeated)
        low, high = summary["pooled_precision_interval"]
        interval = f" [{low:.2f} – {high:.2f}]" if low is not None else ""
        print(
            f"  {level:<16s} précision moy.={_format_optional(summary['mean_precision'])} "
            f"cumulée={_format_optional(summary['pooled_precision'])}{interval} "
            f"prédictions={summary['predictions_per_partition']:.1f} FP={summary['false_positives_per_partition']:.1f} "
            f"par découpage, découpages avec prédictions={summary['partitions_with_predictions']}/{summary['partitions']}"
        )
    print(
        "  Note: avec plusieurs découpages, la publication est décidée ici (règle D): "
        "moyenne >= précision de publication et borne basse de Wilson (95 %, cumulée) >= celle-ci - 0.05."
    )


def cmd_train(args):
    """Train the hierarchical model, evaluate it on outer folds and save it."""
    records = load_artwork_records(args.records, args.aic_dump_dir)
    print(
        "[info] Training hiérarchique: labels issus des coordonnées et de la "
        "hiérarchie; validation groupée par œuvre et cible géographique."
    )
    print("[info] Chargement du modèle NER et extraction des candidats...")
    candidates_by_artwork = extract_all_candidates(records, load_ner_pipeline())
    candidate_count = sum(len(candidates) for candidates in candidates_by_artwork.values())
    print(f"[info] {candidate_count} candidats NER bruts.")

    nominatim_client = None if args.no_nominatim else make_nominatim_client(args)
    print("[info] Géocodage et scores NLI des candidats...")
    table = build_label_table(
        args, records, candidates_by_artwork, nominatim_client, NliScorer(cache_path=args.nli_cache)
    )
    print(f"[info] {len(table)} candidats avec étiquettes géographiques.")
    if table.empty:
        raise ValueError("No candidate labels were generated.")
    print(f"[info] Niveaux: {table['label_level'].value_counts().to_dict()}")
    print(f"[info] Statuts: {table['label_status'].value_counts().to_dict()}")

    training_options = {
        "n_splits": args.n_splits,
        "regularization_values": args.regularization_values,
        "minimum_recall": args.minimum_work_recall,
        "minimum_positive_groups": args.minimum_positive_groups,
        "minimum_prediction_groups": args.minimum_prediction_groups,
        "minimum_predictions": args.minimum_predictions,
        "threshold_margin": args.threshold_margin,
        "prediction_model": args.prediction_model,
        "inner_repeats": args.inner_repeats,
        "pooled_levels": not args.separate_levels,
    }
    model = train_hierarchical_model(table, **training_options)
    nested_metrics = evaluate_hierarchical_grouped_cv(
        records,
        table,
        n_splits=args.outer_splits,
        training_options=training_options,
    )
    model["nested_cv_metrics"] = nested_metrics
    repeated = None
    if args.outer_repeats > 1:
        repeated = evaluate_repeated_grouped_cv(
            records,
            table,
            repeats=args.outer_repeats,
            n_jobs=args.outer_jobs,
            n_splits=args.outer_splits,
            training_options=training_options,
        )
        model["repeated_cv_metrics"] = repeated
    model["deployable_levels"] = deployable_levels(
        model, nested_metrics, args.minimum_prediction_groups, args.minimum_predictions, repeated,
        publication_precision=args.publication_precision,
    )
    model["deployment_rule"] = deployment_rule_text(repeated, args.publication_precision)
    model["training_metadata"] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_file": str(args.records),
        "records_sha256": file_sha256(args.records),
        "record_count": len(records),
        "candidate_count": len(table),
        "label_strategy": "hierarchical_geographic_labels",
        "geographic_labels_used": True,
        "geocoder": "GeoNames+Nominatim" if nominatim_client else "GeoNames only",
        "target_precisions": model["target_precisions"],
        "minimum_work_recall": args.minimum_work_recall,
    }

    print_training_report(model, nested_metrics, args.minimum_work_recall)
    if repeated is not None:
        print_repeated_cv_report(repeated)
        print(f"[info] Règle de déploiement: {model['deployment_rule']}")
        print(f"[info] Niveaux activés: {model['deployable_levels'] or 'aucun (abstention)'}")
    joblib.dump(model, args.model_out)
    print(f"\n[ok] Modèle hiérarchique sauvegardé dans {args.model_out}")


# ---------------------------------------------------------------------------
# train-legacy
# ---------------------------------------------------------------------------

def print_identity_report(identity):
    """Print the name and distance metrics of the legacy model."""
    print("\n=== Identité et proximité géographique (in-sample — indicatif) ===")
    print(f"  identity_accuracy (noms flous): {identity['identity_accuracy']:.3f}")
    print(f"  erreurs d'identité: {identity['wrong_identity_count']} / {identity['total_depicted']}")
    if identity["coordinate_accuracy"] is not None:
        print(
            f"  coordonnées à <= {identity['coordinate_tolerance_km']:.1f} km: "
            f"{identity['coordinate_accuracy']:.3f} "
            f"({identity['coordinate_evaluable']} œuvres; "
            f"couverture géocodeur {identity['coordinate_candidate_coverage']:.3f})"
        )
    if identity["city_proximity_accuracy"] is not None:
        print(
            f"  proximité du centre-ville annoté (<= {identity['city_tolerance_km']:.1f} km): "
            f"{identity['city_proximity_accuracy']:.3f} "
            f"({identity['city_evaluable']} œuvres; "
            f"couverture géocodeur {identity['city_candidate_coverage']:.3f})"
        )
    if identity["wrong_identity"]:
        print("  Exemples d'erreurs :")
        for err in identity["wrong_identity"][:5]:
            distance = err["distance_km"]
            distance_text = f"{distance:.1f} km" if distance is not None else "indisponible"
            print(
                f"    - {err['id']}: prédit '{err['predicted']}', "
                f"réel '{err['actual']}', distance: {distance_text}"
            )


def cmd_train_legacy(args):
    """Train the legacy classifier on fuzzy name labels (no dump enrichment, as before)."""
    print(f"[info] Chargement de {args.records}...")
    records = load_records(args.records).get("unique_artworks")
    print(f"[info] {len(records)} œuvres annotées chargées.")
    place_status_counts = Counter(
        record.get("annotations", {}).get("place_status", "missing") for record in records
    )
    print(f"[info] Répartition des annotations: {dict(sorted(place_status_counts.items()))}")
    print(
        "[info] Labels d'entraînement: correspondance floue des noms avec "
        "depicted_place (pas de labels géographiques hiérarchiques)."
    )

    print("[info] Chargement du modèle NER et extraction des candidats...")
    candidates_by_artwork = extract_all_candidates(records, load_ner_pipeline())
    print(f"[info]   -> {sum(len(v) for v in candidates_by_artwork.values())} candidats bruts extraits.")

    table = build_training_table(records, candidates_by_artwork)
    if len(table) == 0:
        print("[erreur] Table vide : vérifie que le NER détecte bien des LOC sur tes textes.", file=sys.stderr)
        sys.exit(1)
    print(f"[info]   -> {len(table)} lignes candidates, {int(table['label'].sum())} labels positifs par nom.")

    print("[info] Entraînement (validation croisée groupée par œuvre)...")
    model = train_logistic_model(table, n_splits=args.n_splits, minimum_recall=args.minimum_recall)
    model["training_metadata"] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_file": str(args.records),
        "records_sha256": file_sha256(args.records),
        "record_count": len(records),
        "place_status_counts": dict(place_status_counts),
        "label_strategy": "fuzzy_name_match",
        "geographic_labels_used": False,
        "candidate_count": len(table),
        "positive_label_count": int(table["label"].sum()),
    }

    print("\n=== Classifieur binaire (labels par nom) ===")
    print(f"C retenu           : {model['C']}")
    print(f"Seuil d'acceptation : {model['threshold']:.3f}")
    print("Coefficients du classifieur textuel :")
    for feature, coef in sorted(model["coefficients"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {feature:<24s} {coef:+.3f}")
    print(f"Intercept           : {model['intercept']:+.3f}")
    print(
        "\nMétriques OOF au niveau candidat (labels par nom; utilisées pour "
        "choisir C et le seuil, pas un test final indépendant) :"
    )
    for key, value in model["cv_metrics"].items():
        print(f"  {key}: {value}")

    # Artwork-level and identity metrics on the whole annotated set: in-sample,
    # indicative only (the out-of-fold cv_metrics above are the honest ones).
    results = predict_with_model(records, candidates_by_artwork, model)
    detection = evaluate_binary_predictions(records, results, threshold=model["threshold"])
    missing_message = f"[avertissement] Gazetteer introuvable: {args.gazetteer}; Nominatim sera utilisé seul."
    with open_gazetteer(args.gazetteer, missing_message) as gazetteer_conn:
        identity = evaluate_place_identity(
            records,
            results,
            gazetteer_conn=gazetteer_conn,
            nominatim_client=make_nominatim_client(args),
            coordinate_tolerance_km=args.coordinate_tolerance_km,
            city_tolerance_km=args.city_tolerance_km,
        )

    print("\n=== Détection par œuvre (in-sample, labels par nom — indicatif) ===")
    for key in ("precision", "recall", "f1", "accuracy"):
        print(f"  {key}: {detection[key]:.3f}")
    print_identity_report(identity)

    joblib.dump(model, args.model_out)
    print(f"\n[ok] Modèle sauvegardé dans {args.model_out} (métadonnées de données et de labels incluses).")


# ---------------------------------------------------------------------------
# audit-labels
# ---------------------------------------------------------------------------

def cmd_audit_labels(args):
    """Export the hierarchical label of every candidate to JSON, without training."""
    records = load_artwork_records(args.records, args.aic_dump_dir)
    print("[info] Extraction des candidats NER...")
    candidates_by_artwork = extract_all_candidates(records, load_ner_pipeline())
    nominatim_client = None if args.no_nominatim else make_nominatim_client(args)
    table = build_label_table(args, records, candidates_by_artwork, nominatim_client)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "records_file": str(args.records),
            "records_sha256": file_sha256(args.records),
            "record_count": len(records),
            "label_strategy": "hierarchical_geographic_audit",
            "used_for_model_training": False,
            "geocoder": "GeoNames+Nominatim" if nominatim_client else "GeoNames only",
            "tolerances_km": {
                "exact_place": args.exact_tolerance_km,
                "neighborhood": args.neighborhood_tolerance_km,
                "city": args.city_tolerance_km,
            },
        },
        "label_counts": table["label_level"].value_counts().to_dict(),
        "status_counts": table["label_status"].value_counts().to_dict(),
        "labels": json.loads(table.to_json(orient="records", force_ascii=False)),
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, ensure_ascii=False, indent=2)

    print(f"[info] Répartition des niveaux: {report['label_counts']}")
    print(f"[info] Répartition des statuts: {report['status_counts']}")
    print(f"[ok] Étiquettes exportées dans {output_path}")


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

def print_model_provenance(model):
    """Print what a saved model was trained on, from its metadata."""
    training_metadata = model.get("training_metadata")
    if not training_metadata:
        print(
            "[avertissement] Ce modèle ne contient pas de métadonnées de training; "
            "son jeu de données et sa stratégie de labels sont inconnus."
        )
        return
    print(
        "[info] Modèle entraîné avec "
        f"{training_metadata.get('label_strategy', 'labels inconnus')} sur "
        f"{training_metadata.get('record_count', 'n')} œuvres; "
        "labels géographiques utilisés: "
        f"{training_metadata.get('geographic_labels_used', 'inconnu')}; "
        f"jeu SHA-256 {training_metadata.get('records_sha256', 'indisponible')[:12]}."
    )


def predict_hierarchical(args, model, records, candidates_by_artwork):
    """Predict with a hierarchical model and write one entry per artwork."""
    missing_message = f"[avertissement] Gazetteer introuvable: {args.gazetteer}; Nominatim sera utilisé seul."
    with open_gazetteer(args.gazetteer, missing_message) as gazetteer_conn:
        results = predict_with_hierarchical_model(
            records,
            candidates_by_artwork,
            model,
            gazetteer_conn=gazetteer_conn,
            nominatim_client=make_nominatim_client(args),
            geocode_top_k=args.geocode_top_k,
            nli_scorer=NliScorer(cache_path=args.nli_cache) if model_uses_nli(model) else None,
            llm=LocalLlm(args.llm_model) if model_uses_llm(model) else None,
            wikidata_client=WikidataClient(cache_path=args.wikidata_cache) if model_uses_llm_candidates(model) else None,
        )

    output = []
    for record in records:
        artwork = record.get("artwork", record)
        result = results.get(artwork.get("id"), {})
        prediction = result.get("prediction")
        output.append({
            "id": artwork.get("id"),
            "title": artwork.get("title"),
            "place_status_predicted": "depicted" if prediction else "uncertain",
            "top_candidate": prediction,
            "all_candidates": result.get("candidates", []),
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predicted_count = sum(item["place_status_predicted"] == "depicted" for item in output)
    print(
        f"[ok] {predicted_count}/{len(output)} œuvres ont une prédiction "
        "hiérarchique au-dessus du seuil; les autres sont incertaines."
    )
    print(f"[ok] Résultats écrits dans {output_path}")


def predict_legacy(args, model, records, candidates_by_artwork):
    """Predict with a legacy name-based model, geocode the top candidates and write the output."""
    print("[info] Application du modèle...")
    results = predict_with_model(records, candidates_by_artwork, model)
    missing_message = f"[avertissement] Gazetteer introuvable: {args.gazetteer}; Nominatim sera utilisé seul."
    with open_gazetteer(args.gazetteer, missing_message) as gazetteer_conn:
        geocode_candidates(
            results,
            conn=gazetteer_conn,
            nominatim_client=make_nominatim_client(args),
            limit_per_artwork=args.geocode_top_k,
        )

    threshold = model["threshold"]
    output = []
    for record in records:
        artwork = record.get("artwork", record)
        places = results.get(artwork.get("id"), [])
        accepted = [p for p in places if p["score_heuristique"] >= threshold]
        output.append({
            "id": artwork.get("id"),
            "title": artwork.get("title"),
            "place_status_predicted": "depicted" if accepted else "none_or_mentioned_only",
            # Best candidate, accepted or not: useful to review near misses.
            "top_candidate": places[0] if places else None,
            "all_candidates": places,
        })

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    n_depicted = sum(1 for o in output if o["place_status_predicted"] == "depicted")
    print(f"\n[ok] {len(output)} œuvres traitées, {n_depicted} avec un lieu accepté.")
    print(f"[ok] Résultats écrits dans {args.output}")
    print(
        f"\n[rappel] Les {args.geocode_top_k} meilleurs candidats maximum par œuvre sont géocodés. "
        "Les résultats Nominatim incluent l'attribution OpenStreetMap et peuvent être mis en cache."
    )


def cmd_predict(args):
    """Apply a saved model (hierarchical or legacy) to new artworks."""
    print(f"[info] Chargement du modèle depuis {args.model_in}...")
    model = joblib.load(args.model_in)
    print_model_provenance(model)

    records = load_artwork_records(args.records, args.aic_dump_dir)
    print("[info] Chargement du modèle NER et extraction des candidats...")
    candidates_by_artwork = extract_all_candidates(records, load_ner_pipeline())

    if model.get("model_type") == "hierarchical_geographic_logistic_regression":
        predict_hierarchical(args, model, records, candidates_by_artwork)
    else:
        predict_legacy(args, model, records, candidates_by_artwork)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def add_geocoder_arguments(parser):
    """Add the AIC dump and Nominatim options shared by every command."""
    parser.add_argument(
        "--aic-dump-dir",
        default=None,
        help="Dump AIC local pour les champs de contexte (défaut: data/raw/artic-api-data/json/artworks).",
    )
    parser.add_argument("--nominatim-url", default=None, help="Endpoint Nominatim configurable pour pouvoir changer de service.")
    parser.add_argument("--nominatim-reverse-url", default=None, help="Endpoint reverse Nominatim (déduit de --nominatim-url par défaut).")
    parser.add_argument("--nominatim-user-agent", default=None, help="User-Agent identifiant l'application; configurer un contact pour l'usage réel.")
    parser.add_argument("--nominatim-cache", default=None, help="Cache SQLite persistant (défaut: data/processed/nominatim_cache.sqlite).")
    parser.add_argument(
        "--wikidata",
        action="store_true",
        help="Cherche dans Wikidata (labels, alias) les lieux précis que Nominatim ne trouve pas dans la zone d'une ancre.",
    )
    parser.add_argument("--wikidata-cache", default=None, help="Cache SQLite Wikidata (défaut: data/processed/wikidata_cache.sqlite).")
    parser.add_argument(
        "--nli-cache",
        default=DEFAULT_NLI_CACHE,
        help=f"Cache SQLite des scores NLI (défaut: {DEFAULT_NLI_CACHE}).",
    )


def add_label_arguments(parser):
    """Add the gazetteer, label tolerance and --no-nominatim options of train/audit-labels."""
    parser.add_argument("--gazetteer", default="data/gazetter/geonames.db", help="Base SQLite GeoNames.")
    parser.add_argument("--exact-tolerance-km", type=float, default=0.25)
    parser.add_argument("--neighborhood-tolerance-km", type=float, default=2.0)
    parser.add_argument("--city-tolerance-km", type=float, default=25.0)
    parser.add_argument(
        "--no-nominatim",
        action="store_true",
        help="N'utiliser que GeoNames local; les candidats non résolus restent non évaluables.",
    )


def main():
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Entraîne le modèle sur un jeu annoté.")
    train_parser.add_argument("--records", required=True, help="JSON des œuvres annotées.")
    train_parser.add_argument(
        "--model-out",
        default="results/model_hierarchical.joblib",
        help="Fichier de sortie du modèle hiérarchique.",
    )
    train_parser.add_argument("--n-splits", type=int, default=5, help="Nombre de folds pour la validation croisée.")
    train_parser.add_argument("--outer-splits", type=int, default=5, help="Nombre de folds externes d’évaluation.")
    train_parser.add_argument(
        "--outer-repeats",
        type=int,
        default=20,
        help="Découpages mélangés de la validation externe (défaut: 20, règle D). 1 = ancien découpage fixe seul.",
    )
    train_parser.add_argument("--outer-jobs", type=int, default=4, help="Découpages évalués en parallèle.")
    train_parser.add_argument(
        "--threshold-margin",
        type=float,
        default=0.05,
        help="Les seuils visent cible + marge sur les folds d'entraînement (défaut: 0.05, règle D).",
    )
    train_parser.add_argument(
        "--minimum-work-recall",
        "--minimum-recall",
        dest="minimum_work_recall",
        type=float,
        default=0.5,
        help="Rappel OOF minimal visé au niveau œuvre (défaut: 0.50).",
    )
    train_parser.add_argument(
        "--regularization-values",
        type=float,
        nargs="+",
        default=(0.1, 1.0, 10.0),
        help="Valeurs C testées pour chaque niveau.",
    )
    train_parser.add_argument(
        "--prediction-model",
        choices=("fold_average", "refit"),
        default="fold_average",
        help="fold_average (défaut): prédit avec la moyenne des modèles des folds internes, ceux qui ont réglé le seuil.",
    )
    train_parser.add_argument(
        "--inner-repeats", type=int, default=5, help="Découpages internes moyennés pour régler les seuils (défaut: 5)."
    )
    train_parser.add_argument(
        "--separate-levels",
        action="store_true",
        help="Un modèle par niveau (ancien comportement) au lieu d'un modèle unique partagé par tous les niveaux.",
    )
    train_parser.add_argument("--minimum-positive-groups", type=int, default=5)
    train_parser.add_argument("--minimum-prediction-groups", type=int, default=5)
    train_parser.add_argument("--minimum-predictions", type=int, default=5)
    train_parser.add_argument(
        "--publication-precision",
        type=float,
        default=PUBLICATION_PRECISION,
        help="Précision qu'un niveau doit atteindre en validation répétée pour être publié "
        f"(règle D, défaut {PUBLICATION_PRECISION}); les seuils restent réglés sur 0,90.",
    )
    add_label_arguments(train_parser)
    add_geocoder_arguments(train_parser)
    train_parser.set_defaults(func=cmd_train)

    legacy_train_parser = subparsers.add_parser(
        "train-legacy",
        help="Reproduit l’ancien classifieur à labels par noms flous.",
    )
    legacy_train_parser.add_argument("--records", required=True)
    legacy_train_parser.add_argument("--model-out", default="results/model_name_labels_legacy.joblib")
    legacy_train_parser.add_argument("--n-splits", type=int, default=5)
    legacy_train_parser.add_argument("--minimum-recall", type=float, default=0.8)
    legacy_train_parser.add_argument("--gazetteer", default="data/gazetter/geonames.db")
    legacy_train_parser.add_argument("--coordinate-tolerance-km", type=float, default=5.0)
    legacy_train_parser.add_argument("--city-tolerance-km", type=float, default=30.0)
    add_geocoder_arguments(legacy_train_parser)
    legacy_train_parser.set_defaults(func=cmd_train_legacy)

    labels_parser = subparsers.add_parser(
        "audit-labels",
        help="Génère les étiquettes géographiques hiérarchiques pour inspection.",
    )
    labels_parser.add_argument("--records", required=True, help="JSON du gold standard.")
    labels_parser.add_argument(
        "--output",
        default="results/geographic_candidate_labels.json",
        help="Fichier JSON de sortie pour les étiquettes auditables.",
    )
    add_label_arguments(labels_parser)
    add_geocoder_arguments(labels_parser)
    labels_parser.set_defaults(func=cmd_audit_labels)

    predict_parser = subparsers.add_parser("predict", help="Applique un modèle entraîné à de nouvelles œuvres.")
    predict_parser.add_argument("--records", required=True, help="JSON des œuvres à traiter (annotations optionnelles).")
    predict_parser.add_argument("--model-in", required=True, help="Modèle entraîné (fichier .joblib).")
    predict_parser.add_argument("--output", default="predictions.json", help="Fichier de sortie des prédictions.")
    predict_parser.add_argument("--gazetteer", default="data/gazetter/geonames.db", help="Base SQLite GeoNames.")
    predict_parser.add_argument("--geocode-top-k", type=int, default=3, help="Nombre maximal de candidats géocodés par œuvre.")
    predict_parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help="Modèle Ollama qui lit les œuvres pour les features LLM (modèles hybrides seulement).",
    )
    add_geocoder_arguments(predict_parser)
    predict_parser.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
