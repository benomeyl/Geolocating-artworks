import sqlite3

from src.data.filtering_logreg import (
    GEOGRAPHIC_FEATURE_COLUMNS,
    _artwork_target_cv_groups,
    build_geographic_label_table,
    evaluate_place_identity,
    evaluate_hierarchical_work_predictions,
    evaluate_hierarchical_grouped_cv,
    evaluate_repeated_grouped_cv,
    stable_group_folds,
    wilson_interval,
    FoldAverageClassifier,
    _threshold_for_precision,
    geographic_candidate_label,
    predict_with_hierarchical_model,
    train_hierarchical_model,
)
from src.geolocation.gazetter import NominatimClient, geocode_candidates, resolve_location


class FakeNominatim:
    def __init__(self):
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return [{
            "name": "Example Place",
            "country_code": "FR",
            "latitude": 48.0,
            "longitude": 2.0,
            "feature_code": "city",
            "population": None,
            "source": "Nominatim",
            "attribution": "© OpenStreetMap contributors",
        }]


def test_geographic_candidate_label_falls_back_from_exact_place_to_city():
    record = {
        "annotations": {
            "place_status": "depicted",
            "depicted_place": {
                "name": "Schiedamse poort",
                "precision": "exact_place",
                "latitude": 52.004166666,
                "longitude": 4.361111111,
                "city": "Delft",
                "region": "South Holland",
                "country": "Netherlands",
            },
        }
    }
    city_candidate = {
        "name": "Delft",
        "feature_code": "PPL",
        "source": "GeoNames",
        "latitude": 52.010,
        "longitude": 4.360,
        "hierarchy": {
            "city": "Delft",
            "region": "South Holland",
            "country": "Netherlands",
        },
    }
    exact_candidate = {
        **city_candidate,
        "name": "Schiedamse poort",
        "feature_code": "RSTN",
        "latitude": 52.0042,
        "longitude": 4.3611,
    }

    assert geographic_candidate_label(record, city_candidate)["level"] == "city"
    assert geographic_candidate_label(record, exact_candidate)["level"] == "exact_place"


def test_extended_object_with_the_annotated_name_matches_beyond_the_point_tolerance():
    record = {"annotations": {"place_status": "depicted", "depicted_place": {
        "name": "Champ de Mars", "precision": "exact_place", "latitude": 48.8556, "longitude": 2.2986,
        "city": "Paris", "country": "France",
    }}}
    candidate = {
        "name": "Champ de Mars", "feature_code": "park", "place_class": "leisure", "place_rank": 25,
        "source": "Nominatim", "latitude": 48.8560, "longitude": 2.2920,  # about 490 m away
        "hierarchy": {"city": "Paris", "country": "France"},
    }
    other_object = {**candidate, "name": "Musée du quai Branly"}

    assert geographic_candidate_label(record, candidate)["level"] == "exact_place"
    assert geographic_candidate_label(record, other_object)["level"] == "city"


def test_geographic_candidate_label_does_not_force_unresolved_to_negative():
    record = {
        "annotations": {
            "place_status": "depicted",
            "depicted_place": {
                "name": "Delft",
                "precision": "city",
                "latitude": 52.0,
                "longitude": 4.0,
                "city": "Delft",
                "region": "South Holland",
                "country": "Netherlands",
            },
        }
    }

    label = geographic_candidate_label(record, None)

    assert label["level"] == "unevaluable"
    assert label["status"] == "unevaluable"


def test_geographic_candidate_label_marks_no_place_records_negative():
    record = {"annotations": {"place_status": "mentioned_only"}}

    assert geographic_candidate_label(record, None)["level"] == "none"


def test_geographic_label_table_resolves_candidate_and_emits_city_label():
    class DelftGeocoder:
        def search(self, query):
            return [{
                "name": "Delft",
                "country_code": "NL",
                "latitude": 52.010,
                "longitude": 4.360,
                "feature_code": "city",
                "source": "Nominatim",
                "hierarchy": {
                    "neighborhood": None,
                    "city": "Delft",
                    "region": "South Holland",
                    "country": "Netherlands",
                },
            }]

    records = [{
        "artwork": {"id": "delft-artwork"},
        "annotations": {
            "place_status": "depicted",
            "depicted_place": {
                "name": "Schiedamse poort",
                "precision": "exact_place",
                "latitude": 52.004166666,
                "longitude": 4.361111111,
                "city": "Delft",
                "region": "South Holland",
                "country": "Netherlands",
            },
        },
    }]
    candidates = {
        "delft-artwork": [{
            "place": "Delft",
            "score_ner": 0.9,
            "field": "title",
            "start": 0,
            "end": 5,
            "source_text": "Delft",
        }],
    }

    table = build_geographic_label_table(
        records,
        candidates,
        nominatim_client=DelftGeocoder(),
    )

    assert table.iloc[0]["label_level"] == "city"
    assert table.iloc[0]["label_status"] == "match"
    assert table.iloc[0]["candidate_geolocation"]["name"] == "Delft"


def test_hierarchical_prediction_falls_back_to_city_when_exact_is_below_target():
    class FixedProbabilityModel:
        def __init__(self, probability):
            self.probability = probability

        def predict_proba(self, features):
            return [[1 - self.probability, self.probability]]

    class ExactPlaceGeocoder:
        def search(self, query):
            return [{
                "name": "Schiedamse poort",
                "country_code": "NL",
                "latitude": 52.0042,
                "longitude": 4.3611,
                "feature_code": "yes",
                "place_class": "historic",
                "place_rank": 30,
                "importance": 0.6,
                "source": "Nominatim",
                "hierarchy": {
                    "neighborhood": None,
                    "city": "Delft",
                    "region": "South Holland",
                    "country": "Netherlands",
                },
            }]

    levels = {}
    for level in ("exact_place", "neighborhood", "city", "region", "country"):
        active = level in {"exact_place", "city"}
        levels[level] = {
            "status": "active" if active else "insufficient_positive_groups",
            "model": FixedProbabilityModel(0.99 if level == "exact_place" else 0.91),
            "threshold": 0.90,
            "oof_precision": 0.95 if level == "exact_place" else 0.90,
            "oof_support": 12,
            "target_precision": 0.95 if level == "exact_place" else 0.90,
        }
    model = {
        "feature_columns": GEOGRAPHIC_FEATURE_COLUMNS,
        "levels": levels,
        "specificity_order": ["exact_place", "neighborhood", "city", "region", "country"],
        "deployable_levels": ["city"],
    }
    records = [{"artwork": {"id": 1}}]
    candidates = {1: [{
        "place": "Schiedamse poort",
        "score_ner": 0.95,
        "field": "title",
        "start": 0,
        "end": 17,
        "source_text": "Schiedamse poort",
    }]}

    class ConstantNli:
        def entailment(self, pairs):
            return [0.5] * len(pairs)

    predictions = predict_with_hierarchical_model(
        records,
        candidates,
        model,
        nominatim_client=ExactPlaceGeocoder(),
        nli_scorer=ConstantNli(),
    )

    decision = predictions[1]["prediction"]["decision"]
    assert predictions[1]["place_status_predicted"] is True
    assert decision["level"] == "city"
    assert decision["model_score"] == 0.91
    assert decision["confidence"] == 0.90


def test_hierarchical_training_disables_level_below_independent_group_floor():
    rows = []
    for index in range(12):
        positive = index < 4
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row.update({
            "cv_group": f"group-{index}",
            "artwork_id": index,
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "no_match",
        })
        rows.append(row)

    import pandas as pd

    model = train_hierarchical_model(
        pd.DataFrame(rows),
        minimum_positive_groups=5,
    )

    assert model["levels"]["exact_place"]["status"] == "insufficient_positive_groups"
    assert model["levels"]["exact_place"]["model"] is None


def test_hierarchical_training_selects_oof_thresholds_by_target_precision():
    import pandas as pd

    rows = []
    for index in range(24):
        positive = index < 12
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row["field_title"] = int(positive)
        row.update({
            "cv_group": f"group-{index}",
            "artwork_id": index,
            "place_status": "depicted" if positive else "none",
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "no_match",
            "candidate_level": "exact_place",
        })
        rows.append(row)

    model = train_hierarchical_model(
        pd.DataFrame(rows),
        regularization_values=(1.0,),
        minimum_positive_groups=5,
        minimum_prediction_groups=5,
        minimum_predictions=5,
    )

    exact = model["levels"]["exact_place"]
    assert exact["status"] == "active"
    assert exact["oof_precision"] >= exact["target_precision"]
    assert model["threshold_tuning_work_metrics"]["recall"] == 1.0
    assert model["minimum_work_recall_met"] is True


def test_hierarchical_work_metrics_count_artworks_without_candidates_as_fn():
    import pandas as pd

    table = pd.DataFrame([{
        "artwork_id": "has-candidate",
        "candidate_level": "exact_place",
        "label_status": "match",
    }])
    levels = {
        level: {"status": "insufficient_positive_groups", "threshold": None}
        for level in ("exact_place", "neighborhood", "city", "region", "country")
    }
    specificity = {
        level: index for index, level in enumerate(levels)
    }

    metrics = evaluate_hierarchical_work_predictions(
        table,
        {},
        levels,
        specificity,
        records={
            "has-candidate": "depicted",
            "no-candidate": "depicted",
        },
    )

    assert metrics["false_negatives"] == 2
    assert metrics["depicted_artwork_count"] == 2
    assert metrics["recall"] == 0


def test_city_ground_truth_does_not_validate_an_exact_place_prediction():
    import pandas as pd

    table = pd.DataFrame([{
        "artwork_id": "city-work",
        "candidate_level": "exact_place",
        "label_status": "match",
        "label_level": "city",
    }])
    levels = {
        "exact_place": {"status": "active", "threshold": 0.5},
        "neighborhood": {"status": "insufficient_positive_groups", "threshold": None},
        "city": {"status": "insufficient_positive_groups", "threshold": None},
        "region": {"status": "insufficient_positive_groups", "threshold": None},
        "country": {"status": "insufficient_positive_groups", "threshold": None},
    }
    specificity = {level: index for index, level in enumerate(levels)}

    metrics = evaluate_hierarchical_work_predictions(
        table,
        {0: {"exact_place": 0.9}},
        levels,
        specificity,
        records={"city-work": "depicted"},
    )

    assert metrics["true_positives"] == 0
    assert metrics["mislocated_count"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1


def test_decisions_by_level_count_only_the_level_each_artwork_is_published_at():
    import pandas as pd

    # "city-right" crosses both the city and the country thresholds: it is
    # published at city only. "portrait" (no place shown) is published at
    # country and is wrong there.
    table = pd.DataFrame([
        {"artwork_id": "city-right", "candidate_level": "city", "label_status": "match", "label_level": "city"},
        {"artwork_id": "portrait", "candidate_level": "city", "label_status": "negative", "label_level": "none"},
    ])
    levels = {
        "exact_place": {"status": "insufficient_positive_groups", "threshold": None},
        "neighborhood": {"status": "insufficient_positive_groups", "threshold": None},
        "city": {"status": "active", "threshold": 0.5},
        "region": {"status": "insufficient_positive_groups", "threshold": None},
        "country": {"status": "active", "threshold": 0.5},
    }
    specificity = {level: index for index, level in enumerate(levels)}

    metrics = evaluate_hierarchical_work_predictions(
        table,
        {0: {"city": 0.9, "country": 0.9}, 1: {"city": 0.2, "country": 0.8}},
        levels,
        specificity,
        records={"city-right": "depicted", "portrait": "none"},
    )

    assert metrics["decisions_by_level"]["city"] == {"predictions": 1, "true_positives": 1}
    assert metrics["decisions_by_level"]["country"] == {"predictions": 1, "true_positives": 0}


def test_nested_grouped_evaluation_measures_outer_work_predictions():
    import pandas as pd

    records = []
    rows = []
    for index in range(30):
        positive = index < 15
        artwork_id = f"art-{index}"
        records.append({
            "artwork": {"id": artwork_id},
            "annotations": {"place_status": "depicted" if positive else "none"},
        })
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row["field_title"] = int(positive)
        row.update({
            "artwork_id": artwork_id,
            "cv_group": f"location-group-{index}",
            "place_status": "depicted" if positive else "none",
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "none",
            "candidate_level": "exact_place",
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["artwork_statuses"] = {
        record["artwork"]["id"]: record["annotations"]["place_status"]
        for record in records
    }
    table.attrs["artwork_cv_groups"] = {
        row["artwork_id"]: row["cv_group"] for row in rows
    }

    metrics = evaluate_hierarchical_grouped_cv(
        records,
        table,
        n_splits=3,
        training_options={
            "n_splits": 3,
            "regularization_values": (1.0,),
            "minimum_positive_groups": 3,
            "minimum_prediction_groups": 3,
            "minimum_predictions": 3,
        },
    )

    assert metrics["fold_count"] == 3
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["thresholds_tuned_inside_outer_training_folds"] is True


def test_model_selected_artworks_are_trained_on_but_never_tested():
    import pandas as pd

    records = []
    rows = []
    for index in range(33):
        positive = index < 15 or index >= 30
        artwork_id = f"art-{index}"
        annotations = {"place_status": "depicted" if positive else "none"}
        if index >= 30:
            annotations["ground_truth_source"] = {"sample_stratum": "precise_keywords"}
        records.append({"artwork": {"id": artwork_id}, "annotations": annotations})
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row["field_title"] = int(positive)
        row.update({
            "artwork_id": artwork_id,
            # art-30 depicts the same place as art-0.
            "cv_group": "location-group-0" if index == 30 else f"location-group-{index}",
            "place_status": annotations["place_status"],
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "none",
            "candidate_level": "exact_place",
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["artwork_cv_groups"] = {row["artwork_id"]: row["cv_group"] for row in rows}

    metrics = evaluate_hierarchical_grouped_cv(
        records,
        table,
        n_splits=3,
        training_options={
            "n_splits": 3,
            "regularization_values": (1.0,),
            "minimum_positive_groups": 3,
            "minimum_prediction_groups": 3,
            "minimum_predictions": 3,
        },
    )

    assert metrics["artwork_count"] == 30
    assert metrics["train_only_artwork_count"] == 3
    assert sum(fold["test_artworks"] for fold in metrics["folds"]) == 30
    # art-30 is left out of the fold that tests art-0.
    assert sum(fold["train_only_artworks"] for fold in metrics["folds"]) == 3 * 3 - 1


def test_repeated_evaluation_shuffles_the_partition_with_each_seed():
    import pandas as pd

    records = []
    rows = []
    for index in range(30):
        positive = index < 15
        artwork_id = f"art-{index}"
        records.append({"artwork": {"id": artwork_id}, "annotations": {"place_status": "depicted" if positive else "none"}})
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row["field_title"] = int(positive)
        row.update({
            "artwork_id": artwork_id,
            "cv_group": f"location-group-{index}",
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "none",
            "candidate_level": "exact_place",
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["artwork_cv_groups"] = {row["artwork_id"]: row["cv_group"] for row in rows}
    options = {
        "n_splits": 3,
        "regularization_values": (1.0,),
        "minimum_positive_groups": 3,
        "minimum_prediction_groups": 3,
        "minimum_predictions": 3,
    }

    first = evaluate_hierarchical_grouped_cv(records, table, n_splits=3, training_options=options, shuffle_seed=0)
    second = evaluate_hierarchical_grouped_cv(records, table, n_splits=3, training_options=options, shuffle_seed=1)
    repeated = evaluate_repeated_grouped_cv(records, table, repeats=3, n_splits=3, training_options=options)

    assert sum(fold["metrics"]["artwork_count"] for fold in first["folds"]) == 30
    assert len(first["folds"]) == 3
    assert [fold["test_artwork_ids"] for fold in first["folds"]] != [
        fold["test_artwork_ids"] for fold in second["folds"]
    ]
    assert [run["shuffle_seed"] for run in repeated["runs"]] == [0, 1, 2]
    assert repeated["summary"]["precision"] == (1.0, 0.0)
    assert repeated["metrics_by_level"]["exact_place"]["pooled_precision"] == 1.0


def test_cv_groups_join_artworks_that_share_a_target_entity():
    shared_place = {
        "name": "Dresden Cathedral",
        "precision": "exact_place",
        "wikidata_id": "Q12345",
        "latitude": 51.05349,
        "longitude": 13.73735,
    }
    records = [
        {
            "artwork": {"id": "photo-a"},
            "annotations": {
                "place_status": "depicted",
                "depicted_place": shared_place,
            },
        },
        {
            "artwork": {"id": "photo-b"},
            "annotations": {
                "place_status": "depicted",
                "depicted_place": {**shared_place, "name": "Kathedrale Dresden"},
            },
        },
        {
            "artwork": {"id": "other-place"},
            "annotations": {
                "place_status": "depicted",
                "depicted_place": {
                    **shared_place,
                    "name": "Frauenkirche",
                    "wikidata_id": "Q99999",
                    "latitude": 51.051,
                    "longitude": 13.741,
                },
            },
        },
    ]

    groups = _artwork_target_cv_groups(records)

    assert groups["photo-a"] == groups["photo-b"]
    assert groups["photo-a"] != groups["other-place"]


def test_trusted_geonames_match_beats_an_unrelated_obscure_nominatim_result():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE geonames (name TEXT, asciiname TEXT, latitude REAL, longitude REAL, "
        "country_code TEXT, feature_code TEXT, population INTEGER)"
    )
    connection.execute(
        "INSERT INTO geonames VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("Paris", "Paris", 48.85339, 2.34864, "FR", "PPLC", 2138551),
    )
    nominatim = FakeNominatim()

    geonames_match = resolve_location("Paris", connection, nominatim_client=nominatim)
    fallback_match = resolve_location("Example Place", connection, nominatim_client=nominatim)

    assert geonames_match["source"] == "GeoNames"
    assert fallback_match["source"] == "Nominatim"
    assert nominatim.queries == ["Paris", "Example Place"]
    connection.close()


def test_place_evaluation_uses_nominatim_without_geonames_database():
    nominatim = FakeNominatim()
    records = [{
        "artwork": {"id": 2},
        "annotations": {
            "place_status": "depicted",
            "depicted_place": {
                "name": "Example Place",
                "city": "Example City",
                "latitude": 48.0,
                "longitude": 2.0,
            },
        },
    }]
    results = {2: [{"place": "Example Place", "score_heuristique": 0.9}]}

    metrics = evaluate_place_identity(
        records,
        results,
        nominatim_client=nominatim,
    )

    assert metrics["coordinate_candidate_coverage"] == 1
    assert metrics["city_candidate_coverage"] == 1
    assert nominatim.queries == ["Example Place", "Example City"]


def test_nominatim_client_caches_successful_responses(tmp_path):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return [{
                "name": "Example Place",
                "display_name": "Example Place, France",
                "lat": "48.0",
                "lon": "2.0",
                "type": "city",
                "class": "place",
                "place_rank": 16,
                "importance": 0.8,
                "osm_type": "relation",
                "osm_id": 123,
                "address": {
                    "country_code": "fr",
                    "country": "France",
                    "city": "Paris",
                    "suburb": "Latin Quarter",
                    "state": "Ile-de-France",
                },
            }]

    class FakeSession:
        calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            return FakeResponse()

    session = FakeSession()
    client = NominatimClient(
        user_agent="test-suite/1.0",
        cache_path=tmp_path / "nominatim.sqlite",
        minimum_interval=0,
        session=session,
    )

    first = client.search("Example Place")
    second = client.search("Example Place")

    assert first == second
    assert first[0]["source"] == "Nominatim"
    assert first[0]["country_code"] == "FR"
    assert first[0]["hierarchy"] == {
        "neighborhood": "Latin Quarter",
        "city": "Paris",
        "region": "Ile-de-France",
        "country": "France",
        "country_code": "FR",
    }
    assert session.calls == 1


def test_geonames_candidate_gets_hierarchy_from_cached_nominatim_reverse(tmp_path):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "name": "Paris",
                "lat": "48.85339",
                "lon": "2.34864",
                "type": "city",
                "address": {
                    "country_code": "fr",
                    "country": "France",
                    "city": "Paris",
                    "state": "Ile-de-France",
                },
            }

    class FakeSession:
        calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            return FakeResponse()

    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE geonames (name TEXT, asciiname TEXT, latitude REAL, longitude REAL, "
        "country_code TEXT, feature_code TEXT, population INTEGER)"
    )
    connection.execute(
        "INSERT INTO geonames VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("Paris", "Paris", 48.85339, 2.34864, "FR", "PPLC", 2138551),
    )
    session = FakeSession()
    client = NominatimClient(
        cache_path=tmp_path / "reverse-cache.sqlite",
        minimum_interval=0,
        session=session,
    )
    first = {1: [{"place": "Paris", "score_heuristique": 0.9}]}
    second = {2: [{"place": "Paris", "score_heuristique": 0.8}]}

    geocode_candidates(first, conn=connection, nominatim_client=client)
    geocode_candidates(second, conn=connection, nominatim_client=client)

    assert first[1][0]["geolocation"]["source"] == "GeoNames"
    assert first[1][0]["geolocation"]["hierarchy"]["city"] == "Paris"
    assert first[1][0]["geolocation"]["hierarchy_source"] == "Nominatim"
    assert second[2][0]["geolocation"]["hierarchy"]["region"] == "Ile-de-France"
    # One search (to rank homonyms) and one reverse lookup, both cached for the second artwork.
    assert session.calls == 2
    connection.close()


def test_geocode_candidates_attaches_fallback_result_to_top_k():
    nominatim = FakeNominatim()
    results = {
        1: [{"place": "Example Place", "score_heuristique": 0.9}],
        3: [
            {"place": "Example Place", "score_heuristique": 0.8},
            {"place": "Other Place", "score_heuristique": 0.7},
        ],
        2: [],
    }

    geocode_candidates(results, nominatim_client=nominatim, limit_per_artwork=1)

    assert results[1][0]["geolocation"]["source"] == "Nominatim"
    assert results[1][0]["geolocation"]["latitude"] == 48.0
    assert results[3][0]["geolocation"]["source"] == "Nominatim"
    assert "geolocation" not in results[3][1]
    assert results[2] == []
    assert nominatim.queries == ["Example Place"]


def test_place_evaluation_recognizes_city_when_exact_place_is_not_found():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE geonames (
            name TEXT,
            asciiname TEXT,
            latitude REAL,
            longitude REAL,
            country_code TEXT,
            feature_code TEXT,
            population INTEGER
        )
        """
    )
    connection.execute(
        "INSERT INTO geonames VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("Paris", "Paris", 48.85339, 2.34864, "FR", "PPLC", 2138551),
    )
    records = [{
        "artwork": {"id": 1},
        "annotations": {
            "place_status": "depicted",
            "depicted_place": {
                "name": "Notre-Dame de Paris",
                "city": "Paris",
                "latitude": 48.853,
                "longitude": 2.349,
            },
        },
    }]
    results = {
        1: [{
            "place": "Paris suburb",
            "score_heuristique": 0.9,
            "latitude": 48.98,
            "longitude": 2.349,
        }],
    }

    metrics = evaluate_place_identity(
        records,
        results,
        gazetteer_conn=connection,
        coordinate_tolerance_km=5,
        city_tolerance_km=30,
    )

    assert metrics["identity_accuracy"] == 0
    assert metrics["wrong_identity"][0]["distance_km"] is not None
    assert metrics["wrong_identity"][0]["distance_km"] > 0
    assert metrics["coordinate_accuracy"] == 0
    assert metrics["coordinate_candidate_coverage"] == 1
    assert metrics["city_proximity_accuracy"] == 1
    assert metrics["city_candidate_coverage"] == 1
    assert metrics["city_evaluable"] == 1

    connection.close()

def test_wilson_interval_of_a_small_sample():
    low, high = wilson_interval(18, 22)
    assert (round(low, 2), round(high, 2)) == (0.61, 0.93)
    assert wilson_interval(0, 0) == (None, None)
    assert wilson_interval(10, 10)[1] == 1.0


def _fold_of(artwork_ids, splits):
    return {artwork_ids[index]: fold for fold, (_, test) in enumerate(splits) for index in test}


def test_stable_folds_keep_every_group_together_and_repeat_identically():
    artwork_ids = list(range(40))
    groups = [f"g{artwork_id // 2}" for artwork_id in artwork_ids]
    first = _fold_of(artwork_ids, stable_group_folds(artwork_ids, groups, 5, seed=3))
    second = _fold_of(artwork_ids, stable_group_folds(artwork_ids, groups, 5, seed=3))
    assert first == second
    assert all(first[2 * pair] == first[2 * pair + 1] for pair in range(20))
    other_seed = _fold_of(artwork_ids, stable_group_folds(artwork_ids, groups, 5, seed=4))
    assert other_seed != first


def test_merging_two_groups_only_moves_the_merged_artworks():
    artwork_ids = list(range(60))
    groups = [f"artwork:{artwork_id}" for artwork_id in artwork_ids]
    merged = list(groups)
    merged[41] = merged[40]  # a geocoding fix joins two views of one monument
    for seed in range(5):
        before = _fold_of(artwork_ids, stable_group_folds(artwork_ids, groups, 5, seed))
        after = _fold_of(artwork_ids, stable_group_folds(artwork_ids, merged, 5, seed))
        moved = {artwork_id for artwork_id in artwork_ids if before[artwork_id] != after[artwork_id]}
        assert moved <= {41}
        assert after[40] == after[41]


def _separable_table(count=24):
    import pandas as pd

    rows = []
    for index in range(count):
        positive = index < count // 2
        row = {column: 0.0 for column in GEOGRAPHIC_FEATURE_COLUMNS}
        row["field_title"] = int(positive)
        row.update({
            "cv_group": f"group-{index}",
            "artwork_id": index,
            "label_status": "match" if positive else "negative",
            "label_level": "exact_place" if positive else "no_match",
            "candidate_level": "exact_place",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def test_fold_average_model_predicts_with_the_inner_fold_classifiers():
    model = train_hierarchical_model(
        _separable_table(),
        regularization_values=(1.0,),
        prediction_model="fold_average",
        inner_repeats=2,
    )
    exact = model["levels"]["exact_place"]
    assert exact["status"] == "active"
    assert isinstance(exact["model"], FoldAverageClassifier)
    assert len(exact["model"].classifiers) == 2 * exact["cv_splits"]
    probabilities = exact["model"].predict_proba([[0.0] * len(model["feature_columns"])])
    assert probabilities.shape == (1, 2)


def test_wilson_rule_needs_more_support_than_the_point_precision():
    import numpy as np

    labels = np.array([1] * 10 + [0] * 10)
    probabilities = np.linspace(1.0, 0.0, 20)
    groups = np.array([f"g{index}" for index in range(20)])
    options = {"target_precision": 0.9, "minimum_predictions": 5, "minimum_prediction_groups": 5}
    point = _threshold_for_precision(labels, probabilities, groups, **options)
    wilson = _threshold_for_precision(labels, probabilities, groups, **options, wilson_z=1.645)
    assert point["support"] == 10  # 10/10 is >= 0.9
    assert wilson is None  # the lower bound of 10/10 at z=1.645 is ~0.79


def test_pooled_levels_share_one_classifier_with_a_threshold_per_level():
    model = train_hierarchical_model(
        _separable_table(),
        regularization_values=(1.0,),
        prediction_model="fold_average",
        pooled_levels=True,
    )
    active = [level for level, entry in model["levels"].items() if entry["status"] == "active"]
    assert "exact_place" in active
    shared = {id(model["levels"][level]["model"].classifier) for level in active}
    assert len(shared) == 1
    exact = model["levels"]["exact_place"]
    assert exact["oof_precision"] >= exact["target_precision"]


def test_hybrid_model_gives_the_extra_columns_only_to_the_chosen_levels():
    from src.data.filtering_logreg import _score_rows

    table = _separable_table()
    table["llm_flag"] = table["field_title"]
    model = train_hierarchical_model(
        table,
        regularization_values=(1.0,),
        prediction_model="fold_average",
        pooled_levels=True,
        extra_feature_columns=["llm_flag"],
        extra_feature_levels=["exact_place", "city"],
    )
    assert model["feature_columns"][-1] == "llm_flag"
    assert model["levels"]["exact_place"]["feature_columns"][-1] == "llm_flag"
    assert "llm_flag" not in model["levels"]["country"]["feature_columns"]
    scores = _score_rows(model, table)
    assert scores and all(0.0 <= value <= 1.0 for row in scores.values() for value in row.values())


def test_prediction_computes_llm_features_for_hybrid_models():
    import numpy as np
    import pytest
    from src.data.llm_places import LLM_FEATURE_COLUMNS

    class RecordingModel:
        """Probability = llm_role_depicted, the last column of the level."""

        def __init__(self):
            self.rows = []

        def predict_proba(self, features):
            self.rows.append(np.asarray(features)[0].tolist())
            return [[1 - features[0][-1], features[0][-1]]]

    class CityGeocoder:
        def search(self, query):
            return [{
                "name": "Rouen", "country_code": "FR", "latitude": 49.44, "longitude": 1.10,
                "feature_code": "city", "place_class": "place", "addresstype": "city", "place_rank": 16,
                "importance": 0.7, "source": "Nominatim",
                "hierarchy": {"neighborhood": None, "city": "Rouen", "region": "Normandy", "country": "France"},
            }]

    class FixedLlm:
        def __init__(self):
            self.calls = 0

        def read_places(self, artwork):
            self.calls += 1
            return {"depicts_place": True, "places": [{
                "mention": "Rouen", "name": "Rouen", "type": "city", "city": "Rouen",
                "region": "Normandy", "country": "France", "role": "depicted",
            }]}, 1.0

    columns = GEOGRAPHIC_FEATURE_COLUMNS + LLM_FEATURE_COLUMNS
    city_columns = GEOGRAPHIC_FEATURE_COLUMNS + ["llm_role_depicted"]
    city_model = RecordingModel()
    levels = {level: {"status": "insufficient_positive_groups"} for level in
              ("exact_place", "neighborhood", "region", "country")}
    levels["city"] = {
        "status": "active", "model": city_model, "threshold": 0.5, "oof_precision": 0.9,
        "target_precision": 0.9, "feature_columns": city_columns,
    }
    model = {
        "feature_columns": columns,
        "levels": levels,
        "specificity_order": ["exact_place", "neighborhood", "city", "region", "country"],
        "deployable_levels": ["city"],
    }
    records = [{"artwork": {"id": 1, "title": "Rouen"}}, {"artwork": {"id": 2, "title": "Vase"}}]
    candidates = {1: [{
        "place": "Rouen", "score_ner": 0.95, "field": "title", "start": 0, "end": 5, "source_text": "Rouen",
    }]}

    class ConstantNli:
        def entailment(self, pairs):
            return [0.5] * len(pairs)

    with pytest.raises(ValueError, match="LLM"):
        predict_with_hierarchical_model(
            records, candidates, model, nominatim_client=CityGeocoder(), nli_scorer=ConstantNli(),
        )

    llm = FixedLlm()
    predictions = predict_with_hierarchical_model(
        records, candidates, model, nominatim_client=CityGeocoder(), nli_scorer=ConstantNli(), llm=llm,
    )
    assert llm.calls == 1  # the artwork without candidates is not read
    assert predictions[1]["prediction"]["decision"]["level"] == "city"
    assert predictions[1]["llm_answer"]["depicts_place"] is True
    assert predictions[2]["llm_answer"] is None
    assert city_model.rows[0][-1] == 1
