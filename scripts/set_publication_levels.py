"""Re-apply the publication rule to a saved hierarchical model, without retraining.

The thresholds of a model are tuned for 0.90 (+ margin); which levels are
published is decided afterwards by rule D on the repeated outer validation
stored in the model (`repeated_cv_metrics`). This script recomputes that
decision with another publication precision (run_pipeline.PUBLICATION_PRECISION
by default), stores each level's repeated summary (used as the confidence of
its predictions) and saves the model.

    python scripts/set_publication_levels.py --model-in results/model_hierarchical_v15_hybrid.joblib \
        --model-out results/model_hierarchical_v15_hybrid_pub80.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_pipeline import PUBLICATION_PRECISION, deployable_levels, deployment_rule_text  # noqa: E402


def main():
    """Recompute the published levels of a model and print each level's measured precision."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-in", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--publication-precision", type=float, default=PUBLICATION_PRECISION)
    args = parser.parse_args()

    model = joblib.load(args.model_in)
    repeated = model.get("repeated_cv_metrics")
    if repeated is None:
        parser.error("Le modèle ne contient pas de validation répétée (repeated_cv_metrics).")
    options = (model.get("training_metadata") or {}).get("training_options") or {}
    before = model.get("deployable_levels")
    model["deployable_levels"] = deployable_levels(
        model,
        model["nested_cv_metrics"],
        options.get("minimum_prediction_groups", model.get("minimum_prediction_groups", 5)),
        options.get("minimum_predictions", 5),
        repeated,
        publication_precision=args.publication_precision,
    )
    model["deployment_rule"] = deployment_rule_text(repeated, args.publication_precision)

    print(f"[info] Règle : {model['deployment_rule']}")
    print("  niveau          statut                  précision moy.  cumulée [IC 95 %]   préd./découpage  FP/découpage")
    for level in model["specificity_order"]:
        level_model = model["levels"][level]
        summary = level_model["repeated_cv_summary"]
        low, high = summary["pooled_precision_interval"]
        pooled = f"{summary['pooled_precision']:.3f} [{low:.2f}–{high:.2f}]" if low is not None else "–"
        mean = f"{summary['mean_precision']:.3f}" if summary["mean_precision"] is not None else "–"
        flag = "publié" if level in model["deployable_levels"] else level_model["status"]
        print(
            f"  {level:14s}  {flag:22s}  {mean:>14s}  {pooled:18s}  {summary['predictions_per_partition']:15.1f}"
            f"  {summary['false_positives_per_partition']:12.1f}"
        )
    print(f"[info] Niveaux publiés : {before} -> {model['deployable_levels']}")
    joblib.dump(model, args.model_out)
    print(f"[ok] {args.model_out}")


if __name__ == "__main__":
    main()
