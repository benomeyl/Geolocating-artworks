from src.data.llm_candidates import (
    llm_verified_feature,
    mention_occurrences,
    merge_llm_candidates,
    same_mention,
)

# Levels as the geocoders give them: a Wikidata item or an OSM building is precise, an OSM city is an area.
PRECISE = {"source": "Wikidata", "feature_code": "wikidata_item", "place_class": "wikidata", "place_rank": 30}
CITY = {"source": "Nominatim", "addresstype": "city", "place_rank": 16}
GAP_WRONG = {"name": "Cathédrale Notre-Dame-du-Réal", "latitude": 44.567, "longitude": 6.497, **PRECISE}
GAP_RIGHT = {"name": "Gap Cathedral", "latitude": 44.559, "longitude": 6.079, **PRECISE}
# The centre of Gap is 50 m from its cathedral: it must not hide it.
GAP_CITY = {"name": "Gap", "latitude": 44.5594, "longitude": 6.0786, **CITY}
TITLE = "Photographie de la nef de la cathédrale de Gap"


def _occurrence(place, title=TITLE):
    start = title.find(place)
    return {"place": place, "score_ner": 0.9, "field": "title", "start": start, "end": start + len(place),
            "source_text": title, "title_person_count": 0}


def test_mention_occurrences_finds_the_words_in_every_field_and_ignores_absent_ones():
    occurrences = mention_occurrences({"title": TITLE, "description": "La cathédrale de Gap, Hautes-Alpes"},
                                      "Cathédrale de Gap")
    assert [(o["field"], o["place"]) for o in occurrences] == [
        ("title", "cathédrale de Gap"), ("description", "cathédrale de Gap"),
    ]
    assert mention_occurrences({"title": TITLE}, "Embrun Cathedral") == []


def test_same_mention_needs_the_same_words():
    assert same_mention("cathédrale de Gap", "Cathédrale de Gap")
    assert not same_mention("Paris", "Notre-Dame de Paris")


def test_a_ner_candidate_geocoded_elsewhere_is_moved_to_the_confirmed_place():
    candidates = [([_occurrence("cathédrale de Gap")], GAP_WRONG), ([_occurrence("Gap")], GAP_CITY)]
    verified = [({"mention": "cathédrale de Gap"}, GAP_RIGHT)]

    merged = merge_llm_candidates(candidates, verified, {"title": TITLE})

    assert [(o[0]["place"], location["name"], from_llm) for o, location, from_llm in merged] == [
        ("cathédrale de Gap", "Gap Cathedral", True),
        ("Gap", "Gap", False),
    ]
    assert llm_verified_feature(merged[0][1], verified) == 1
    assert llm_verified_feature(merged[1][1], verified) == 0


def test_a_place_only_the_llm_found_is_added_and_invented_words_are_ignored():
    title = "Manhattan Bridge Looking Up"
    candidates = [([_occurrence("Manhattan", title)], {"name": "Manhattan", "latitude": 40.78, "longitude": -73.97, **CITY})]
    bridge = {"name": "Manhattan Bridge", "latitude": 40.7075, "longitude": -73.9908, **PRECISE}
    verified = [
        ({"mention": "Manhattan Bridge"}, bridge),
        ({"mention": "Brooklyn Bridge"}, {"name": "Brooklyn Bridge", "latitude": 40.7061, "longitude": -73.9969, **PRECISE}),
    ]

    merged = merge_llm_candidates(candidates, verified, {"title": title})

    assert [(o[0]["place"], location["name"], from_llm) for o, location, from_llm in merged] == [
        ("Manhattan", "Manhattan", False),
        ("Manhattan Bridge", "Manhattan Bridge", True),
    ]


def test_a_place_already_among_the_candidates_changes_nothing():
    candidates = [([_occurrence("cathédrale de Gap")], GAP_RIGHT)]
    verified = [({"mention": "Gap Cathedral"}, {**GAP_RIGHT, "latitude": GAP_RIGHT["latitude"] + 0.001})]

    merged = merge_llm_candidates(candidates, verified, {"title": TITLE})

    assert merged == [([_occurrence("cathédrale de Gap")], GAP_RIGHT, False)]
