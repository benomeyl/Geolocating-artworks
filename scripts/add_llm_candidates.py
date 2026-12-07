"""Add the precise places read by the local LLM to a label table, as new candidates.

Input: a table with the LLM features (scripts/add_llm_features.py). Two
tables are written, to be compared with scripts/compare_tables.py:

- <output>_add.pkl: the NER candidates are unchanged; a place read by the
  LLM and confirmed by a gazetteer (data/llm_candidates.py) is added when no
  candidate of the artwork is already there;
- <output>_fix.pkl: same, but a NER candidate with the same words, geocoded
  elsewhere or not at all, is moved to the confirmed place instead of being
  duplicated.

Both have the extra column `llm_verified_place`. Answers come from the LLM
cache: no Ollama is needed for the gold artworks. The "fix" rules are those of
data/llm_candidates.merge_llm_candidates, used at prediction time; only an
existing precise candidate (not a city whose centre is near the monument)
counts as "already there".

    python scripts/add_llm_candidates.py --table results/feature_table_v15_llm.pkl \
        --output results/feature_table_v16
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.filtering_logreg import (  # noqa: E402
    _add_geographic_features,
    _artwork_text_fields,
    _hierarchical_candidate_features,
    _name_similarity,
    _place_status,
    _with_target_hierarchies,
    geographic_candidate_label,
)
from data.llm_candidates import (  # noqa: E402
    LLM_VERIFIED_COLUMN,
    is_precise,
    llm_verified_feature,
    mention_occurrences,
    same_mention,
    same_place,
    verified_precise_places,
)
from data.llm_places import LocalLlm, artwork_prompt, candidate_llm_features  # noqa: E402
from data.nli import NliScorer  # noqa: E402
from geolocation.gazetter import NominatimClient, _with_hierarchy  # noqa: E402
from geolocation.wikidata import WikidataClient  # noqa: E402
from run_pipeline import load_artwork_records  # noqa: E402


def label_columns(record, location):
    """Label columns of a candidate, as in build_geographic_label_table."""
    label = geographic_candidate_label(record, location)
    return {
        "label_level": label["level"],
        "label_status": label["status"],
        "distance_km": label.get("distance_km"),
        "candidate_level": label.get("candidate_level"),
        "geocoder_source": label.get("geocoder_source"),
        "candidate_geolocation": location,
    }


def moved_row(row, record, location):
    """Copy of a NER candidate's row, placed at `location` (text features are kept)."""
    updated = _add_geographic_features(row, location)
    updated.update({
        "geo_name_similarity": _name_similarity(row["place"], location),
        "geo_context_conflict": 0,
        "geo_homonym_count": 0,
        "geo_importance_gap": 0.0,
        **label_columns(record, location),
    })
    return updated


def new_row(artwork, record, occurrences, location, answer, cv_group, nli_scorer):
    """Row of a candidate that only the LLM found."""
    name = occurrences[0]["place"]
    row = _hierarchical_candidate_features(occurrences, location, artwork, nli_scorer)
    row.update(candidate_llm_features(name, answer))
    row.update({
        "artwork_id": artwork.get("id"),
        "cv_group": cv_group,
        "place_status": _place_status(record),
        "place": name,
        **label_columns(record, location),
    })
    return row


def main():
    """Build the "add" and "fix" tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", default="results/feature_table_v15_llm.pkl")
    parser.add_argument("--records", default="data/raw/gold_standard/gold_dataset.json")
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--output", default="results/feature_table_v16", help="Préfixe des deux tables écrites.")
    args = parser.parse_args()

    table = pd.read_pickle(args.table)
    cv_groups = table.attrs["artwork_cv_groups"]
    rows_by_artwork = {artwork_id: rows.to_dict("records") for artwork_id, rows in table.groupby("artwork_id")}
    llm, nominatim_client, wikidata_client = LocalLlm(args.model), NominatimClient(), WikidataClient()
    nli_scorer, reverse_cache = NliScorer(), {}

    tables = {"add": [], "fix": []}
    counts = {"lieux vérifiés": 0, "absents du texte": 0, "déjà candidats": 0, "nouveaux": 0, "déplacés (fix)": 0}
    for record in load_artwork_records(args.records):
        artwork = record["artwork"]
        artwork_id = artwork.get("id")
        rows = rows_by_artwork.get(artwork_id, [])
        cached = llm.cached(artwork_prompt(artwork))
        answer = cached[0] if cached else None
        verified = [
            (place, _with_hierarchy(location, nominatim_client))
            for place, location in verified_precise_places(answer, nominatim_client, wikidata_client)
        ]
        record = _with_target_hierarchies(record, nominatim_client, reverse_cache)
        person_count = max((int(row["title_names_person"]) for row in rows), default=0)
        added, fixed = [dict(row) for row in rows], [dict(row) for row in rows]
        for place, location in verified:
            counts["lieux vérifiés"] += 1
            if any(is_precise(row["candidate_geolocation"]) and same_place(row["candidate_geolocation"], location)
                   for row in added):
                counts["déjà candidats"] += 1
                continue
            occurrences = mention_occurrences(_artwork_text_fields(artwork), place.get("mention"), person_count)
            if not occurrences:
                counts["absents du texte"] += 1
                continue
            counts["nouveaux"] += 1
            row = new_row(artwork, record, occurrences, location, answer, cv_groups.get(artwork_id), nli_scorer)
            added.append(row)
            position = next(
                (index for index, other in enumerate(fixed) if same_mention(other["place"], place.get("mention"))), None
            )
            if position is None:
                fixed.append(dict(row))
            else:
                counts["déplacés (fix)"] += 1
                fixed[position] = moved_row(fixed[position], record, location)
        for name, variant in (("add", added), ("fix", fixed)):
            for row in variant:
                row[LLM_VERIFIED_COLUMN] = llm_verified_feature(row["candidate_geolocation"], verified)
            tables[name].extend(variant)

    print(f"[info] {counts}")
    for name, rows in tables.items():
        result = pd.DataFrame(rows)
        result.attrs = dict(table.attrs)
        path = f"{args.output}_{name}.pkl"
        result.to_pickle(path)
        exact = result[(result["label_status"] == "match") & (result["label_level"] == "exact_place")]
        print(f"[ok] {path} : {len(result)} candidats ; bon lieu exact pour {exact['artwork_id'].nunique()} œuvres")


if __name__ == "__main__":
    main()
