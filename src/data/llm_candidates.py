"""
Precise places read by the local LLM, turned into candidates of the hierarchical model.

Why: for half of the artworks annotated with an exact place, the right
monument is not among the NER candidates (diagnosis of 2026-12-03): the
geocoder does not know its name ("Church of St. Etienne du Mont") or takes a
homonym ("Conway Castle" in the United States). The LLM gives the usual name
and the city or region, which is enough for `llm_places.verify_place` to find
the place in Wikidata or Nominatim.

The LLM never decides: a place becomes a candidate only if
- it is precise (a building, a street... not a city, region or country);
- its words are written in the artwork's metadata (no invented place);
- a gazetteer confirms it in the area given by the LLM.
The hierarchical model then accepts or rejects it like any other candidate.
"""

try:
    from src.data.llm_places import AREA_TYPES, _tokens, distance_km, verify_place
except ImportError:  # pragma: no cover - when run with src/ on sys.path
    from data.llm_places import AREA_TYPES, _tokens, distance_km, verify_place

# Extra feature: the candidate's location is a place read by the LLM and confirmed by a gazetteer.
LLM_VERIFIED_COLUMN = "llm_verified_place"
# Two locations closer than this are the same place.
SAME_PLACE_KM = 0.5
# NER score given to a mention that only the LLM found (median of the NER candidates).
LLM_MENTION_SCORE = 0.99


def verified_precise_places(answer, nominatim_client, wikidata_client):
    """[(place, location)] of the precise places of an LLM answer that a gazetteer confirms.

    Places of origin (where the artwork was made) are left out.
    """
    verified = []
    for place in (answer or {}).get("places", []):
        if place.get("type") in AREA_TYPES or place.get("role") == "origin":
            continue
        location = verify_place(place, nominatim_client, wikidata_client)
        if location is not None:
            verified.append((place, location))
    return verified


def mention_occurrences(text_fields, mention, title_person_count=0):
    """Occurrences of a mention in the artwork's text fields, in the format of the NER candidates."""
    mention = (mention or "").strip()
    occurrences = []
    if not mention:
        return occurrences
    for field, text in text_fields.items():
        start = text.lower().find(mention.lower())
        if start >= 0:
            occurrences.append({
                "place": text[start:start + len(mention)],
                "score_ner": LLM_MENTION_SCORE,
                "field": field,
                "start": start,
                "end": start + len(mention),
                "source_text": text,
                "title_person_count": title_person_count,
            })
    return occurrences


def same_mention(name_a, name_b):
    """True if two mentions have the same words ("Paris" is not "Notre-Dame de Paris")."""
    tokens = _tokens(name_a)
    return bool(tokens) and tokens == _tokens(name_b)


def same_place(location_a, location_b):
    """True if both locations exist and are less than SAME_PLACE_KM apart."""
    if not isinstance(location_a, dict) or not isinstance(location_b, dict):
        return False
    return distance_km(location_a, location_b["latitude"], location_b["longitude"]) <= SAME_PLACE_KM


def is_precise(location):
    """True if a candidate's location is a precise place, not an area.

    The centre of a city can lie a few hundred metres from its cathedral
    (Gap, Paris): an area candidate must neither hide a confirmed monument
    nor be taken for it.
    """
    try:
        from src.data.filtering_logreg import _candidate_geographic_level
    except ImportError:  # pragma: no cover - when run with src/ on sys.path
        from data.filtering_logreg import _candidate_geographic_level
    return isinstance(location, dict) and _candidate_geographic_level(location) == "exact_place"


def merge_llm_candidates(candidates, verified, text_fields):
    """NER candidates completed with the places the LLM read and a gazetteer confirmed ("fix" variant).

    `candidates` is a list of (occurrences, location) for the NER candidates,
    `verified` the result of `verified_precise_places`. For each confirmed place:
    - a candidate already within SAME_PLACE_KM: nothing changes;
    - words absent from the metadata: the place is ignored;
    - a NER candidate with the same words (`same_mention`), geocoded
      elsewhere or not at all, is moved to the confirmed place;
    - otherwise a new candidate is added.
    Returns a list of (occurrences, location, from_llm), from_llm being true
    for moved and added candidates. Same rules as scripts/add_llm_candidates.py,
    which applies them to the rows of a label table.
    """
    merged = [(occurrences, location, False) for occurrences, location in candidates]
    person_count = max((occurrence.get("title_person_count", 0) for occurrences, _ in candidates
                        for occurrence in occurrences), default=0)
    for place, location in verified:
        if any(is_precise(existing) and same_place(existing, location) for _, existing, _ in merged):
            continue
        occurrences = mention_occurrences(text_fields, place.get("mention"), person_count)
        if not occurrences:
            continue
        position = next(
            (index for index, (existing, _, _) in enumerate(merged)
             if same_mention(existing[0]["place"], place.get("mention"))),
            None,
        )
        if position is None:
            merged.append((occurrences, location, True))
        else:
            merged[position] = (merged[position][0], location, True)
    return merged


def llm_verified_feature(location, verified):
    """LLM_VERIFIED_COLUMN of a candidate: 1 if it is precise and located at one of the confirmed places."""
    return int(is_precise(location) and any(same_place(location, confirmed) for _, confirmed in verified))
