"""
Candidate extraction, features, labels, training and prediction of depicted places.

Pipeline (see docs/pipeline.md for the full picture):

1. `extract_candidate_artwork` runs the NER on the text fields of an artwork
   and keeps cleaned LOC mentions ("candidates").
2. Occurrences of the same name are grouped; `candidate_features`,
   `artwork_context_features` and `_add_geographic_features` describe each
   group with textual, contextual and geocoding features.
3. `build_geographic_label_table` geocodes the candidates of annotated
   artworks and labels each one at the most specific matching level
   (`geographic_candidate_label`).
4. `train_hierarchical_model` fits one logistic regression per geographic
   level (exact_place ... country) and picks a threshold that reaches the
   level's target precision; `evaluate_hierarchical_grouped_cv` re-runs the
   whole procedure on outer folds to decide which levels can be deployed.
5. `predict_with_hierarchical_model` returns, for each artwork, the most
   specific deployable level whose threshold is crossed, or abstains.

Everything is text-only: no visual data enters the features.

The module also keeps the older name-based model (`build_training_table`,
`train_logistic_model`, `predict_with_model` and the evaluation helpers that
go with it), still used by `src/main.py` and `run_pipeline.py train-legacy`.
"""

import difflib
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

try:
    from src.data.llm_candidates import (
        LLM_VERIFIED_COLUMN, llm_verified_feature, merge_llm_candidates, verified_precise_places,
    )
    from src.data.llm_places import LLM_FEATURE_COLUMNS, candidate_llm_features
    from src.geolocation.gazetter import _with_hierarchy, haversine_distance_km, resolve_artwork_places, resolve_location
except ModuleNotFoundError:
    from data.llm_candidates import (
        LLM_VERIFIED_COLUMN, llm_verified_feature, merge_llm_candidates, verified_precise_places,
    )
    from data.llm_places import LLM_FEATURE_COLUMNS, candidate_llm_features
    from geolocation.gazetter import _with_hierarchy, haversine_distance_km, resolve_artwork_places, resolve_location


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GENERIC_WORDS = {
    # Articles and prepositions.
    "the", "of", "de", "du", "des", "la", "le", "les", "l", "d", "di", "del",
    "der", "die", "das", "van", "von", "al", "el",
    # Common place types (en, fr, de, it, es, nl).
    "cathedral", "cathedrale", "church", "eglise", "chapel",
    "chapelle", "abbey", "abbaye", "castle", "chateau", "palace", "palais",
    "bridge", "pont", "gate", "porte", "tower", "tour", "square", "place",
    "street", "rue", "avenue", "boulevard", "station", "gare", "market",
    "marche", "harbour", "harbor", "port", "basilica", "basilique",
    "kathedrale", "kirche", "schloss", "burg", "dom", "duomo", "chiesa",
    "iglesia", "catedral", "kerk", "poort", "brug", "toren",
}

# Phrases near a mention that suggest it is (or is not) the depicted place.
POSITIVES_LABELS = [
    "view of", "depicting", "depicts", "shows", "showing", "landscape of", "painting of",
    "painting depicting", "painting showing", "vue sur", "vue de", "vue du", "représente",
    "représentant", "paysage de", "scène à", "peinture de", "peinture représentant",
    "peinture montrant", "photo de", "photographie de", "photographie représentant",
    "photographie montrant",
]
NEGATIVES_LABELS = [
    "born in", "died in", "studied in", "trained in", "exhibited in", "acquired",
    "né à", "mort à", "formé à", "exposé à", "collection", "purchased", "donated",
    "moved to", "returned to", "during his stay", "painted in", "peint à",
]

# Text fields read by the NER, in a fixed order. Each one becomes a binary
# feature ("field_title", ...) whose weight is learned by the model.
FIELD_NAMES = [
    "title", "alt_titles", "themes", "subjects", "description", "short_description", "styles",
]

# Minimum NER score for a candidate. Deliberately low: it only removes noise,
# the score itself is a feature (score_ner_max) weighted by the model.
DEFAULT_NER_FLOOR = 0.2

# Features of the legacy name-based model. The order is fixed so that
# training and prediction agree.
FEATURE_COLUMNS = [f"field_{field}" for field in FIELD_NAMES] + [
    "n_fields",
    "has_positive_marker",
    "has_negative_marker",
    "score_ner_max",
]

# Geographic levels, from the most to the least specific.
GEOGRAPHIC_LEVELS = [
    "exact_place",
    "neighborhood",
    "city",
    "region",
    "country",
]
_SPECIFICITY = {level: index for index, level in enumerate(GEOGRAPHIC_LEVELS)}
_GEOGRAPHIC_LABEL_LEVELS = set(GEOGRAPHIC_LEVELS)
# 0.90 for every level (decided 2026-11-05): with rule D the thresholds aim
# at target + 0.05 on the training folds, and 0.95 + 0.05 is out of reach.
GEOGRAPHIC_TARGET_PRECISION = {
    "exact_place": 0.90,
    "neighborhood": 0.90,
    "city": 0.90,
    "region": 0.90,
    "country": 0.90,
}
# NLI features: entailment probability of each hypothesis given the title
# and the passage around the mention (see nli_features, data/nli.py).
# "This artwork depicts {place}" is avoided: "depicts Vase" is true of a vase.
NLI_HYPOTHESES = {
    "nli_view": "This artwork shows a view of the place {place}.",
    "nli_scene": "The scene shown in this artwork is located in {place}.",
    "nli_is_place": "{place} is a geographic location.",
    "nli_made_in": "This artwork was made in {place}.",
    "nli_artist_life": "The artist was born or lived in {place}.",
}
NLI_FEATURE_COLUMNS = list(NLI_HYPOTHESES)
# How much more the NLI model believes "depicted" than "made or lived there"
# (see nli_features). Not in GEOGRAPHIC_FEATURE_COLUMNS: on 10 shuffled
# partitions (results/compare_t13_t8.log) it changed neither precision nor
# recall beyond the noise, the five NLI scores already carry it.
NLI_CONTRAST_COLUMNS = ["nli_depicted_minus_origin"]
# Role of the mention in its sentence (mention_role_features): the words
# just before it and its position in the title. Not in
# GEOGRAPHIC_FEATURE_COLUMNS: no gain on 10 shuffled partitions
# (results/compare_t11_t12.log); the cues are rare in terse AIC titles and
# the 60-character markers and NLI scores already carry most of them.
MENTION_ROLE_COLUMNS = [
    "role_depiction_cue",
    "role_origin_cue",
    "role_location_preposition",
    "role_from",
    "role_title_head",
    "role_title_after_comma",
    "role_institution_name",
]
# Portraits and objects: "Alfred Stieglitz and Georgia O'Keeffe, New York
# City" names a city but depicts people (guideline of 2026-11-05: "X, city"
# is a depicted city unless the artwork is a portrait or an object).
# Candidate features, not yet in GEOGRAPHIC_FEATURE_COLUMNS.
PORTRAIT_FEATURE_COLUMNS = ["title_names_person", "subject_people", "title_place_suffix"]
# AIC subjects that describe people rather than a place.
_PEOPLE_SUBJECT_WORDS = {
    "portrait", "portraits", "man", "men", "woman", "women", "child", "children", "girl", "girls", "boy",
    "boys", "family", "families", "couple", "couples", "people", "figure", "figures", "self-portraits",
}
# Minimum NER score of a person name in the title.
_PERSON_NER_FLOOR = 0.5
# Homonyms of the chosen location (gazetter.resolve_artwork_places). Not in
# GEOGRAPHIC_FEATURE_COLUMNS: AUC alone 0.54, recall lower on 9/10 partitions;
# most false positives are artworks without a depicted place, not homonyms.
HOMONYM_FEATURE_COLUMNS = ["geo_homonym_count", "geo_importance_gap"]

GEOGRAPHIC_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    f"geo_level_{level}" for level in GEOGRAPHIC_LEVELS
] + [
    "geo_resolved",
    "geo_source_geonames",
    "geo_source_nominatim",
    "geo_has_neighborhood",
    "geo_has_city",
    "geo_has_region",
    "geo_has_country",
    "geo_importance",
    "geo_place_rank",
] + [
    "object_non_pictorial",
    "in_place_of_origin",
    "in_artist_display",
    "in_provenance_or_exhibition",
] + [
    "geo_name_similarity",
    "geo_context_conflict",
] + NLI_FEATURE_COLUMNS

# Label of each text field in the NLI premise.
_NLI_FIELD_LABELS = {
    "alt_titles": "Other titles",
    "description": "Description",
    "short_description": "Description",
    "themes": "Themes",
    "subjects": "Subjects",
    "styles": "Styles",
}

# AIC object types (artwork_type_title) that do not depict a scene: a place
# in their title is where they come from ("Kantharos, Attica"). Pictorial
# types (Print, Photograph, Painting...) and unknown types are not listed.
NON_PICTORIAL_ARTWORK_TYPES = {
    "vessel", "coin", "glass", "costume and accessories", "sculpture", "ceramics",
    "decorative arts", "metalwork", "furniture", "furnishings", "religious/ritual object",
    "arms", "armor", "architectural fragment", "textile", "coverings and hangings",
    "mask", "funerary object", "basketry", "design",
}

# Words that are never a place on their own (NER artefacts such as "of").
_ENTITY_STOPWORDS = _GENERIC_WORDS | {"a", "an", "and", "with", "et", "y", "e", "und"}
# Lowercase connectors that reveal a truncated entity start
# ("of Control" for "Line of Control").
_LEADING_CONNECTORS = {
    "of", "the", "de", "du", "des", "del", "della", "di", "da", "von", "van", "der",
}
# Single characters allowed between two pieces of one entity ("N" "." "Y").
# No space: entities separated by a space or ". " stay distinct
# ("Dresden. Albert Square").
_ENTITY_JOINERS = set(".-–'’")
_STRIPPED_PUNCTUATION = " \t\n,;:!?()[]{}\"«»“”‘’'"

# Nominatim `addresstype` / `type` values with an unambiguous level.
_NOMINATIM_TYPE_LEVELS = {
    "country": "country",
    "state": "region",
    "region": "region",
    "province": "region",
    "state_district": "region",
    "county": "region",
    "city": "city",
    "town": "city",
    "village": "city",
    "municipality": "city",
    "hamlet": "city",
    "neighbourhood": "neighborhood",
    "neighborhood": "neighborhood",
    "suburb": "neighborhood",
    "quarter": "neighborhood",
    "borough": "neighborhood",
    "city_district": "neighborhood",
    "city_block": "neighborhood",
}
# GeoNames codes of large areas (natural region, archipelago, mountains...).
_GEONAMES_REGION_CODES = {"RGN", "RGNE", "RGNH", "AREA", "ISLS", "PEN", "MTS", "VAL"}

# Hierarchy fields a candidate must have for a non-match to count as a real
# negative, by annotated precision (otherwise the label is unevaluable).
_REQUIRED_HIERARCHY = {
    "exact_place": ("city", "region", "country"),
    "neighborhood": ("city", "region", "country"),
    "city": ("city", "region", "country"),
    "region": ("region", "country"),
    "country": ("country",),
}


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _artwork(record):
    """Return the artwork payload of a record (records may also be bare artworks)."""
    return record.get("artwork", record)


def _place_status(record):
    """Return the annotated place_status of a record, or None."""
    return record.get("annotations", {}).get("place_status")


def _artwork_statuses(records):
    """Map artwork id to annotated place_status."""
    return {_artwork(record).get("id"): _place_status(record) for record in records}


# Strata selected by the model (sorted by its own score): training only,
# never scored, otherwise they inflate the outer-CV metrics.
TRAIN_ONLY_STRATA = {"precise_keywords"}


def _train_only_artwork_ids(records):
    """Ids of the artworks whose annotation comes from a model-selected stratum."""
    return {
        _artwork(record).get("id")
        for record in records
        if (record.get("annotations", {}).get("ground_truth_source") or {}).get("sample_stratum")
        in TRAIN_ONLY_STRATA
    }


def wilson_interval(successes, total, z=1.96):
    """95 % Wilson score interval of a proportion successes/total, (None, None) if total is 0.

    Unlike the normal approximation p ± 1.96·sqrt(p(1-p)/n), it stays within
    [0, 1] and remains reliable for small samples and proportions near 1,
    which is the case of the precisions measured here (e.g. 29/38).
    """
    if not total:
        return None, None
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return float(centre - half_width), float(centre + half_width)


def _ratio(numerator, denominator):
    """Return numerator / denominator, or 0.0 when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def _f1(precision, recall):
    """Harmonic mean of precision and recall (0.0 when both are zero)."""
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _valid_coordinates(place):
    """Return (latitude, longitude) when `place` holds valid coordinates, else None."""
    if not isinstance(place, dict):
        return None
    try:
        latitude = float(place["latitude"])
        longitude = float(place["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    return latitude, longitude


def _levels_up_to(level):
    """Levels at least as specific as `level` (cumulative positives of its model)."""
    return {candidate for candidate in GEOGRAPHIC_LEVELS if _SPECIFICITY[candidate] <= _SPECIFICITY[level]}


# ---------------------------------------------------------------------------
# Keyword pre-filter
# ---------------------------------------------------------------------------

def _flatten_keywords(keywords):
    """Flatten the nested keyword structure of keywords.json into a list of strings."""
    if isinstance(keywords, dict):
        flattened = []
        for value in keywords.values():
            flattened.extend(_flatten_keywords(value))
        return flattened
    if isinstance(keywords, (list, tuple, set)):
        return [str(keyword) for keyword in keywords]
    return [str(keywords)]


def _keyword_pattern(keyword):
    """Case-insensitive regex matching `keyword` as a whole word."""
    escaped_keyword = re.escape(keyword.strip())
    return re.compile(r"(?<!\w)" + escaped_keyword + r"(?!\w)", re.IGNORECASE)


def filter_by_keywords(combined_texts, keywords):
    """
    Keep the artworks whose combined text contains at least one keyword.

    Parameters:
    combined_texts (dict): Artwork id -> combined text of the artwork.
    keywords (dict or list): The nested keyword structure from keywords.json,
        or a flat list of keywords.

    Returns:
    dict: {"filtered_artworks": [{"id": 1, "matched_keywords": ["street"]}, ...]}
    """
    keyword_patterns = [
        (keyword, _keyword_pattern(keyword))
        for keyword in _flatten_keywords(keywords)
        if keyword.strip()
    ]
    artworks_df = pd.DataFrame(combined_texts.items(), columns=["id", "combined_text"])
    artworks_df["matched_keywords"] = artworks_df["combined_text"].fillna("").apply(
        lambda text: [keyword for keyword, pattern in keyword_patterns if pattern.search(text)]
    )
    filtered_artworks = artworks_df.loc[
        artworks_df["matched_keywords"].str.len() > 0,
        ["id", "matched_keywords"],
    ].to_dict(orient="records")
    return {"filtered_artworks": filtered_artworks}


# ---------------------------------------------------------------------------
# NER candidate extraction and cleaning
# ---------------------------------------------------------------------------

def _is_word_char(character):
    """True for letters, digits and combining accents."""
    return character.isalnum() or unicodedata.category(character) == "Mn"


def _in_word(text, index):
    """True if text[index] belongs to a word; an apostrophe between letters does ("Akbar's")."""
    if not 0 <= index < len(text):
        return False
    if _is_word_char(text[index]):
        return True
    return (
        text[index] in "'’"
        and 0 < index < len(text) - 1
        and _is_word_char(text[index - 1])
        and _is_word_char(text[index + 1])
    )


def _merge_entity_pieces(text, entities):
    """Extend NER spans to whole words and merge pieces of the same entity.

    Two spans are merged when they overlap or are separated by a single
    joiner character ("N.Y", "Pirna-Posta"); the merged score is the maximum.
    """
    spans = []
    for entity in sorted(entities, key=lambda item: item["start"]):
        start, end = entity["start"], entity["end"]
        while start > 0 and _in_word(text, start - 1) and _in_word(text, start):
            start -= 1
        while end < len(text) and _in_word(text, end - 1) and _in_word(text, end):
            end += 1
        score = float(entity["score"])
        if spans:
            previous = spans[-1]
            gap = text[previous["end"]:start]
            if start <= previous["end"] or (len(gap) == 1 and gap in _ENTITY_JOINERS):
                previous["end"] = max(previous["end"], end)
                previous["score"] = max(previous["score"], score)
                continue
        spans.append({"start": start, "end": end, "score": score})
    return spans


def _trim_entity_span(text, start, end):
    """Remove punctuation, a "d'" elision and repair a leading connector.

    Returns the corrected (start, end).
    """
    while start < end and text[start] in _STRIPPED_PUNCTUATION:
        start += 1
    while end > start and text[end - 1] in _STRIPPED_PUNCTUATION:
        end -= 1
    # A final dot is kept only in abbreviations ("N.Y.").
    if end > start and text[end - 1] == "." and "." not in text[start:end - 1]:
        end -= 1

    elision = re.match(r"d['’]", text[start:end])
    if elision:
        start += elision.end()

    first_word = re.match(r"\w+", text[start:end])
    if first_word and first_word.group(0) in _LEADING_CONNECTORS and first_word.end() < end - start:
        previous_word = re.search(r"(\w+)\s+$", text[:start])
        if previous_word and previous_word.group(1)[:1].isupper():
            # "of Control" -> "Line of Control".
            start = previous_word.start(1)
        else:
            start += first_word.end()
            while start < end and text[start].isspace():
                start += 1
    return start, end


def _clean_entity_spans(text, entities):
    """
    Repair raw NER LOC spans using the source text.

    Names are read back from `text` through the offsets (not from the
    tokenizer's decoded `word`, which inserts spaces: "Saint - Lazare").
    Spans cut inside a word are extended to the whole word, adjacent pieces
    of one entity are merged, and spans that cannot be a place name (a single
    letter, a function word) are dropped.

    Returns a list of {"start", "end", "score", "surface"} dicts.
    """
    cleaned = []
    for span in _merge_entity_pieces(text, entities):
        start, end = _trim_entity_span(text, span["start"], span["end"])
        surface = text[start:end]
        letter_count = sum(character.isalpha() for character in surface)
        if letter_count < 2 or _normalize_place_name(surface) in _ENTITY_STOPWORDS:
            continue
        cleaned.append({**span, "start": start, "end": end, "surface": surface})
    return cleaned


def _artwork_text_fields(artwork):
    """Return the text of each field in FIELD_NAMES (lists are joined)."""
    return {
        "title": artwork.get("title") or "",
        "alt_titles": " / ".join(artwork.get("alt_titles") or []),
        "description": artwork.get("description") or "",
        "short_description": artwork.get("short_description") or "",
        "themes": " ".join(artwork.get("theme_titles") or []),
        "subjects": " ".join(artwork.get("subject_titles") or []),
        "styles": " ".join(artwork.get("style_titles") or []),
    }


def extract_candidate_artwork(artwork, ner, threshold=DEFAULT_NER_FLOOR):
    """
    Extract cleaned LOC candidates from the text fields of an artwork.

    Each candidate keeps its source field and its position in that field
    (needed for the context markers). `threshold` is a low noise floor, not
    the acceptance threshold: it is applied after cleaning, to the best score
    of the merged pieces, and the score itself stays a model feature.
    """
    candidates = []
    title_person_count = 0
    for field, text in _artwork_text_fields(artwork).items():
        if not text.strip():
            continue
        entities = ner(text)
        if field == "title":
            title_person_count = sum(
                1 for result in entities if result["entity_group"] == "PER" and result["score"] >= _PERSON_NER_FLOOR
            )
        locations = [result for result in entities if result["entity_group"] == "LOC"]
        for span in _clean_entity_spans(text, locations):
            if span["score"] >= threshold:
                candidates.append({
                    "place": span["surface"],
                    "score_ner": round(span["score"], 3),
                    "field": field,
                    "start": span["start"],
                    "end": span["end"],
                    "source_text": text,
                })
    # Artwork-level clue, copied to every candidate (see portrait_features).
    for candidate in candidates:
        candidate["title_person_count"] = title_person_count
    return candidates


def extract_all_candidates(records, ner, threshold=DEFAULT_NER_FLOOR):
    """
    Run `extract_candidate_artwork` on every record, keyed by artwork id.

    The NER runs once; the raw candidates are reused both to build the
    training table and to predict.
    """
    return {
        _artwork(record).get("id"): extract_candidate_artwork(_artwork(record), ner, threshold=threshold)
        for record in records
    }


# ---------------------------------------------------------------------------
# Candidate features
# ---------------------------------------------------------------------------

def local_context(text, start, end, window=60):
    """Return the lowercased text around text[start:end], `window` characters each side."""
    return text[max(0, start - window):end + window].lower()


def group_candidates_by_place(candidates):
    """Group candidate occurrences by place name (case-insensitive)."""
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["place"].lower().strip()].append(candidate)
    return groups


def _has_marker(occurrences, markers):
    """True if any marker appears in the local context of any occurrence."""
    return any(
        any(marker in local_context(c["source_text"], c["start"], c["end"]) for marker in markers)
        for c in occurrences
    )


def candidate_features(occurrences):
    """
    Raw textual features of one grouped candidate (all its occurrences).

    The logistic regression learns how to weight them: fields where the
    place appears, number of fields, positive/negative context markers and
    best NER score.
    """
    found_fields = {c["field"] for c in occurrences}
    features = {f"field_{field}": int(field in found_fields) for field in FIELD_NAMES}
    features["n_fields"] = len(found_fields)
    features["has_positive_marker"] = int(_has_marker(occurrences, POSITIVES_LABELS))
    features["has_negative_marker"] = int(_has_marker(occurrences, NEGATIVES_LABELS))
    features["score_ner_max"] = max(c["score_ner"] for c in occurrences)
    return features


# Words just before a mention that announce what is shown ("View of Delft")
# or where the artwork or its author comes from ("printed in London").
_DEPICTION_CUES = [
    "view of", "views of", "view from", "view in", "view near", "scene in", "scene at", "street in",
    "landscape near", "landscape at", "vue de", "vue du", "vue des", "vue prise de", "veduta di",
    "veduta del", "ansicht von", "blick auf", "vista de",
]
_ORIGIN_CUES = [
    "born in", "died in", "lived in", "living in", "studied in", "worked in", "working in", "trained in",
    "made in", "printed in", "published in", "published by", "manufactured in", "produced in",
    "exhibited in", "exhibition in", "acquired in", "purchased in", "settled in", "moved to",
    "returned to", "emigrated to", "né à", "née à", "mort à", "morte à", "imprimé à", "publié à",
    "fabriqué à", "geboren in", "gestorben in", "gedruckt in",
]
_LOCATION_PREPOSITIONS = ["in", "at", "near", "on", "à", "au", "en", "bei", "nahe", "près de", "a", "presso"]
# Words before ("University of Chicago") or after ("Chicago Tribune") a
# place name that make it part of an institution's name.
_INSTITUTION_BEFORE = [
    "university of", "college of", "museum of", "institute of", "academy of", "school of", "bank of",
    "society of", "art institute of", "gallery of", "library of", "université de", "musée de",
]
_INSTITUTION_AFTER = {
    "university", "college", "museum", "gallery", "institute", "school", "academy", "tribune", "times",
    "herald", "daily", "news", "press", "company", "co", "corporation", "inc", "bank", "railroad",
    "railway", "society", "club", "league", "symphony", "orchestra", "magazine", "journal", "gazette",
}
_TITLE_ARTICLES = {"", "the", "a", "an", "le", "la", "les", "l'", "il", "lo", "der", "die", "das", "el"}


def _cue_pattern(cues):
    """Regex matching text that ends with one of `cues` (whole words), followed by optional spaces."""
    alternatives = "|".join(sorted((re.escape(cue) for cue in cues), key=len, reverse=True))
    return re.compile(rf"(?:^|[^\w])(?:{alternatives})\s*$")


_DEPICTION_PATTERN = _cue_pattern(_DEPICTION_CUES)
_ORIGIN_PATTERN = _cue_pattern(_ORIGIN_CUES)
_PREPOSITION_PATTERN = _cue_pattern(_LOCATION_PREPOSITIONS)
_FROM_PATTERN = _cue_pattern(["from", "depuis", "von", "da"])
_INSTITUTION_BEFORE_PATTERN = _cue_pattern(_INSTITUTION_BEFORE)


def _text_before(occurrence, characters=40):
    """Lowercased plain text just before a mention, on one line."""
    before = occurrence["source_text"][max(0, occurrence["start"] - characters):occurrence["start"]]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>?", " ", before)).lower()


def _first_word_after(occurrence):
    """Lowercased first word after a mention (punctuation stripped), or ""."""
    after = re.sub(r"<[^>]+>", " ", occurrence["source_text"][occurrence["end"]:occurrence["end"] + 30])
    match = re.match(r"\s*([\w'’]+)", after)
    return match.group(1).lower() if match else ""


def mention_role_features(occurrences):
    """Role of a grouped candidate in its text, from the words around each occurrence (any occurrence counts).

    - role_depiction_cue: "View of X", "Scene in X", "Vue de X";
    - role_origin_cue: "printed in X", "born in X", "published by X";
    - role_location_preposition: "in/at/near X" without an origin verb;
    - role_from: "X from Y" (Y is often the viewpoint);
    - role_title_head: the title starts with the mention ("Pont Neuf, Paris" for Pont Neuf);
    - role_title_after_comma: the mention follows a comma in the title (Paris in the same title);
    - role_institution_name: "University of X", "X Tribune".
    """
    features = dict.fromkeys(MENTION_ROLE_COLUMNS, 0)
    for occurrence in occurrences:
        before = _text_before(occurrence)
        origin = bool(_ORIGIN_PATTERN.search(before))
        features["role_depiction_cue"] |= int(bool(_DEPICTION_PATTERN.search(before)))
        features["role_origin_cue"] |= int(origin)
        features["role_location_preposition"] |= int(not origin and bool(_PREPOSITION_PATTERN.search(before)))
        features["role_from"] |= int(bool(_FROM_PATTERN.search(before)))
        features["role_institution_name"] |= int(
            bool(_INSTITUTION_BEFORE_PATTERN.search(before)) or _first_word_after(occurrence) in _INSTITUTION_AFTER
        )
        if occurrence["field"] == "title":
            title_before = occurrence["source_text"][:occurrence["start"]].strip().lower()
            features["role_title_head"] |= int(title_before in _TITLE_ARTICLES)
            features["role_title_after_comma"] |= int(title_before.endswith(","))
    return features


def portrait_features(occurrences, artwork):
    """Clues that a title naming a place describes people or an object rather than the place.

    - title_names_person: the NER found a person's name in the title;
    - subject_people: an AIC subject describes people ("Portraits", "Women");
    - title_place_suffix: the mention ends the title after a comma or
      "in/at" ("Le Pont Neuf, Paris", "Bridge in St. Petersburg").
    """
    subjects = " ".join(artwork.get("subject_titles") or []).lower()
    subject_words = set(re.findall(r"[\w-]+", subjects))
    suffix = False
    for occurrence in occurrences:
        if occurrence["field"] != "title":
            continue
        text = occurrence["source_text"]
        before = text[:occurrence["start"]].rstrip().lower()
        after = text[occurrence["end"]:].strip()
        suffix |= (before.endswith(",") or before.endswith((" in", " at"))) and (
            not after or after[0] in ",;:()[]–—-."
        )
    return {
        "title_names_person": int(occurrences[0].get("title_person_count", 0) > 0),
        "subject_people": int(bool(subject_words & _PEOPLE_SUBJECT_WORDS)),
        "title_place_suffix": int(suffix),
    }


def _plain_text(text):
    """Text without HTML tags (AIC descriptions are HTML) and with collapsed spaces."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def nli_premise(occurrences, artwork, window=300):
    """
    Text read by the NLI model for a grouped candidate.

    Always the title, then the passage (`window` characters each side) around
    the best-scored occurrence outside the title, or, for a place found only
    in the title, the beginning of the description, which tells what the
    object is ("Vase" alone is ambiguous).
    """
    premise = f"Title: {_plain_text(artwork.get('title'))}."
    outside_title = [occurrence for occurrence in occurrences if occurrence["field"] != "title"]
    if outside_title:
        best = max(outside_title, key=lambda occurrence: occurrence["score_ner"])
        text = best["source_text"]
        passage = _plain_text(text[max(0, best["start"] - window):best["end"] + window])
        return f"{premise} {_NLI_FIELD_LABELS.get(best['field'], 'Text')}: {passage}"
    description = _plain_text(artwork.get("short_description") or artwork.get("description"))
    return f"{premise} Description: {description[:2 * window]}" if description else premise


def nli_features(occurrences, artwork, nli_scorer):
    """Entailment probability of each NLI_HYPOTHESES for a grouped candidate, and their contrast.

    `nli_depicted_minus_origin` compares the best "depicted" hypothesis with
    the best "made or lived there" one: both can be high for the same place
    ("View of Delft" by a Delft painter), only their difference says which
    reading the model prefers.
    """
    premise = nli_premise(occurrences, artwork)
    place = occurrences[0]["place"]
    scores = nli_scorer.entailment([
        (premise, hypothesis.format(place=place)) for hypothesis in NLI_HYPOTHESES.values()
    ])
    features = dict(zip(NLI_FEATURE_COLUMNS, scores))
    features["nli_depicted_minus_origin"] = (
        max(features["nli_view"], features["nli_scene"])
        - max(features["nli_made_in"], features["nli_artist_life"])
    )
    return features


def _mentions(text, place_name):
    """True if the normalized place name appears as whole words in `text`."""
    place = _normalize_place_name(place_name)
    return bool(place) and f" {place} " in f" {_normalize_place_name(text)} "


def artwork_context_features(artwork, place_name):
    """
    AIC context clues for a candidate (see aic.CONTEXT_FIELDS).

    These fields never produce candidates. They only tell whether the place
    found in the title/description is also the artwork's place of origin,
    appears in the artist's biography ("born Leiden") or in the provenance /
    exhibition history, and whether the object is non-pictorial (a vessel, a
    coin...). The model learns the weight of each clue.

    `has_context_metadata` is computed for models trained before it was
    removed from GEOGRAPHIC_FEATURE_COLUMNS: it only flagged AIC records and
    the model used it as a source shortcut (21 % depicted places among AIC
    gold artworks versus 70 % elsewhere).
    """
    history = " ".join(
        str(artwork.get(field) or "")
        for field in ("exhibition_history", "provenance_text", "credit_line")
    )
    origin = artwork.get("place_of_origin") or ""
    artist = artwork.get("artist_display") or ""
    artwork_type = str(artwork.get("artwork_type_title") or "").casefold()
    return {
        "has_context_metadata": int(bool(origin or artist or history.strip())),
        "object_non_pictorial": int(artwork_type in NON_PICTORIAL_ARTWORK_TYPES),
        "in_place_of_origin": int(_mentions(origin, place_name)),
        "in_artist_display": int(_mentions(artist, place_name)),
        "in_provenance_or_exhibition": int(_mentions(history, place_name)),
    }


def _add_geographic_features(features, location):
    """Return a copy of `features` with the geocoding features of `location`."""
    location = location or {}
    candidate_level = _candidate_geographic_level(location)
    hierarchy = location.get("hierarchy") or {}
    result = dict(features)
    for level in GEOGRAPHIC_LEVELS:
        result[f"geo_level_{level}"] = int(candidate_level == level)
    result.update({
        "geo_resolved": int(bool(location)),
        "geo_source_geonames": int(location.get("source") == "GeoNames"),
        "geo_source_nominatim": int(location.get("source") == "Nominatim"),
        "geo_has_neighborhood": int(bool(hierarchy.get("neighborhood"))),
        "geo_has_city": int(bool(hierarchy.get("city"))),
        "geo_has_region": int(bool(hierarchy.get("region"))),
        "geo_has_country": int(bool(hierarchy.get("country") or location.get("country_code"))),
        "geo_importance": float(location.get("importance") or 0.0),
        "geo_place_rank": float(location.get("place_rank") or 0.0),
    })
    return result


def _name_similarity(place_name, location):
    """Similarity (0-1) between a candidate and the name of its geocoded location.

    1.0 when the significant words of one name are contained in the other's
    ("Rouen Cathedral" / "Cathédrale de Rouen"), otherwise the character
    similarity. Low values flag geocodes unrelated to the mention ("Louvre"
    -> "Γουβιά"), but also legitimate translations ("Venice" -> "Venezia").
    """
    resolved_name = (location or {}).get("name")
    candidate, resolved = _normalize_place_name(place_name), _normalize_place_name(resolved_name)
    if not candidate or not resolved:
        return 0.0
    candidate_tokens, resolved_tokens = _core_tokens(place_name), _core_tokens(resolved_name)
    if candidate_tokens and resolved_tokens and (
        candidate_tokens <= resolved_tokens or resolved_tokens <= candidate_tokens
    ):
        return 1.0
    return difflib.SequenceMatcher(None, candidate, resolved).ratio()


def _hierarchical_candidate_features(occurrences, location, artwork, nli_scorer=None):
    """All features of a grouped candidate used by the hierarchical model (NLI ones with a scorer)."""
    place_name = occurrences[0]["place"]
    features = _add_geographic_features(candidate_features(occurrences), location)
    features.update(artwork_context_features(artwork, place_name))
    features["geo_name_similarity"] = _name_similarity(place_name, location)
    features["geo_context_conflict"] = int(bool((location or {}).get("context_conflict")))
    features.update(mention_role_features(occurrences))
    features.update(portrait_features(occurrences, artwork))
    features["geo_homonym_count"] = int((location or {}).get("homonym_count") or 0)
    features["geo_importance_gap"] = float((location or {}).get("importance_gap") or 0.0)
    if nli_scorer is not None:
        features.update(nli_features(occurrences, artwork, nli_scorer))
    return features


# ---------------------------------------------------------------------------
# Place-name matching
# ---------------------------------------------------------------------------

def _normalize_place_name(name):
    """Lowercase, strip accents and punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKD", (name or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _core_tokens(name):
    """Normalized tokens of a name, without articles and generic place words."""
    return {t for t in _normalize_place_name(name).split() if t not in _GENERIC_WORDS}


def fuzzy_match(name_a, name_b, threshold=0.85):
    """
    Lenient name match ignoring accents, articles and generic words
    ("cathédrale de Rouen" == "Rouen Cathedral").
    """
    a, b = _normalize_place_name(name_a), _normalize_place_name(name_b)
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = _core_tokens(name_a), _core_tokens(name_b)
    if ta and tb and (ta <= tb or tb <= ta):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


# ---------------------------------------------------------------------------
# Geographic level of a geocoded candidate
# ---------------------------------------------------------------------------

def _geonames_level(feature_code):
    """Geographic level of a GeoNames feature code."""
    if feature_code.startswith("PCL"):
        return "country"
    # ADM1/ADM2 (state, département, US county) are regions; ADM3+ is most
    # often a municipality (comune, Gemeinde).
    if feature_code.startswith(("ADM1", "ADM2", "ADMD")) or feature_code in _GEONAMES_REGION_CODES:
        return "region"
    if feature_code == "PPLX":
        return "neighborhood"
    if feature_code.startswith(("PPL", "ADM")):
        return "city"
    return "exact_place"


def _place_rank(location):
    """Nominatim place_rank as an int (0 when missing or invalid)."""
    try:
        return int(location.get("place_rank") or 0)
    except (TypeError, ValueError):
        return 0


def _nominatim_level(location):
    """Geographic level of a Nominatim result, or None if it cannot be told."""
    for key in ("addresstype", "feature_code"):
        level = _NOMINATIM_TYPE_LEVELS.get(str(location.get(key) or "").casefold())
        if level:
            return level
    place_rank = _place_rank(location)
    place_type = str(location.get("feature_code") or "").casefold()
    place_class = str(location.get("place_class") or "").casefold()
    # Administrative boundaries have no telling type: their level comes from
    # place_rank (4 country, 8 state, 12 county, 16 city, 20 suburb).
    if place_rank and (place_type == "administrative" or place_class == "boundary"):
        if place_rank <= 4:
            return "country"
        if place_rank <= 12:
            return "region"
        if place_rank <= 19:
            return "city"
        if place_rank <= 24:
            return "neighborhood"
    if place_rank >= 25:
        return "exact_place"
    if place_class and place_class not in {"place", "boundary"}:
        return "exact_place"
    return None


def _candidate_geographic_level(location):
    """Geographic level of a geocoded location (GeoNames or Nominatim), or None."""
    if not location:
        return None
    if location.get("source") == "GeoNames":
        return _geonames_level(str(location.get("feature_code") or "").upper())
    return _nominatim_level(location)


def _geocode_artwork(grouped_candidates, alternatives_cache, gazetteer_conn, nominatim_client):
    """Geocode the grouped candidates of one artwork together (see gazetter.resolve_artwork_places).

    Returns one location (or None) per group, in order.
    """
    if not grouped_candidates or (gazetteer_conn is None and nominatim_client is None):
        return [None] * len(grouped_candidates)
    mentions = [(occurrences[0]["place"], occurrences) for occurrences in grouped_candidates]
    resolved = resolve_artwork_places(mentions, gazetteer_conn, nominatim_client, alternatives_cache)
    return [resolved[name] for name, _ in mentions]


# ---------------------------------------------------------------------------
# Hierarchical labels
# ---------------------------------------------------------------------------

def _unevaluable(distance_km=None, **details):
    """Label for a candidate that can be neither positive nor negative."""
    return {"level": "unevaluable", "status": "unevaluable", "distance_km": distance_km, **details}


def _hierarchy_matches(target, candidate_location, candidate_level):
    """Tell whether the candidate shares the target's country, region, city and neighborhood.

    Names are compared both to the annotation and to the target hierarchy
    obtained by reverse geocoding (`resolved_hierarchy`), which is in the
    geocoder's language ("Sachsen") while the annotation may be in English
    ("Saxony"). Countries also match by ISO code.
    """
    hierarchy = candidate_location.get("hierarchy") or {}
    target_hierarchy = target.get("resolved_hierarchy") or {}
    candidate_name = _normalize_place_name(candidate_location.get("name"))

    def value_matches(field):
        """True if the candidate's value for `field` equals the target's (annotated or reverse-geocoded)."""
        target_values = {
            value
            for value in (
                _normalize_place_name(target.get(field)),
                _normalize_place_name(target_hierarchy.get(field)),
            )
            if value
        }
        resolved_value = _normalize_place_name(hierarchy.get(field))
        if not resolved_value and candidate_level == field:
            resolved_value = candidate_name
        return bool(resolved_value and resolved_value in target_values)

    target_country_code = (
        target.get("country_code") or target_hierarchy.get("country_code") or ""
    ).upper()
    candidate_country_code = (
        hierarchy.get("country_code") or candidate_location.get("country_code") or ""
    ).upper()
    target_name = _normalize_place_name(target.get("name"))
    return {
        # Same object by name: used for extended objects (streets, parks,
        # squares, piers) whose geocoded point can lie far from the annotated one.
        "exact_name": fuzzy_match(target.get("name"), candidate_location.get("name")),
        "country": value_matches("country") or bool(
            target_country_code and target_country_code == candidate_country_code
        ),
        "region": value_matches("region"),
        "city": value_matches("city"),
        "neighborhood": bool(
            target_name
            and (
                _normalize_place_name(hierarchy.get("neighborhood")) == target_name
                or (candidate_level == "neighborhood" and candidate_name == target_name)
            )
        ),
    }


def _matched_level(precision, candidate_level, distance, matches, tolerances):
    """Most specific level at which the candidate matches a target of `precision`."""
    exact_tolerance_km, neighborhood_tolerance_km, city_tolerance_km = tolerances
    if precision == "exact_place":
        # A point within exact_tolerance_km, or the same name within
        # neighborhood_tolerance_km: "Champ de Mars" geocoded 500 m from
        # the annotated point is still the Champ de Mars.
        if candidate_level == "exact_place" and (
            distance <= exact_tolerance_km
            or (matches["exact_name"] and distance <= neighborhood_tolerance_km)
        ):
            return "exact_place"
        if matches["city"]:
            return "city"
    elif precision == "neighborhood":
        if matches["neighborhood"] or (
            candidate_level == "exact_place" and distance <= neighborhood_tolerance_km
        ):
            return "neighborhood"
        if matches["city"]:
            return "city"
    elif precision == "city":
        if matches["city"] or (
            candidate_level in {"exact_place", "neighborhood", "city"}
            and distance <= city_tolerance_km
        ):
            return "city"
    elif precision == "region" and matches["region"]:
        return "region"
    elif precision == "country" and matches["country"]:
        return "country"

    # Fall back to a coarser level shared with the target.
    if precision not in {"region", "country"} and matches["region"]:
        return "region"
    if matches["country"]:
        return "country"
    return None


def _label_against_target(target, candidate_location, tolerances):
    """Label a geocoded candidate against one annotated depicted place."""
    precision = target.get("precision")
    if precision not in _GEOGRAPHIC_LABEL_LEVELS:
        return _unevaluable()
    target_coordinates = _valid_coordinates(target)
    candidate_coordinates = _valid_coordinates(candidate_location)
    if target_coordinates is None or candidate_coordinates is None:
        return _unevaluable()

    distance = haversine_distance_km(*target_coordinates, *candidate_coordinates)
    candidate_level = _candidate_geographic_level(candidate_location)
    details = {"candidate_level": candidate_level, "geocoder_source": candidate_location.get("source")}
    matches = _hierarchy_matches(target, candidate_location, candidate_level)
    matched_level = _matched_level(precision, candidate_level, distance, matches, tolerances)

    hierarchy = candidate_location.get("hierarchy") or {}
    if matched_level is None and not any(hierarchy.get(field) for field in _REQUIRED_HIERARCHY[precision]):
        # Without a hierarchy, a non-match proves nothing.
        return _unevaluable(distance, **details)
    return {
        "level": matched_level or "no_match",
        "status": "match" if matched_level else "negative",
        "distance_km": distance,
        **details,
    }


def _label_against_several_targets(depicted_places, candidate_location, tolerances):
    """Label against each target and keep the most specific match."""
    labels = [
        _label_against_target(depicted_place, candidate_location, tolerances)
        for depicted_place in depicted_places
    ]
    matching_labels = [label for label in labels if label["status"] == "match"]
    if matching_labels:
        return min(matching_labels, key=lambda label: _SPECIFICITY[label["level"]])
    if any(label["status"] == "unevaluable" for label in labels):
        return _unevaluable(
            next((label.get("distance_km") for label in labels if label.get("distance_km") is not None), None),
            candidate_level=labels[0].get("candidate_level"),
            geocoder_source=labels[0].get("geocoder_source"),
        )
    return labels[0]


def geographic_candidate_label(
    record,
    candidate_location,
    *,
    exact_tolerance_km=0.25,
    neighborhood_tolerance_km=2.0,
    city_tolerance_km=25.0,
):
    """
    Label a candidate at the most specific level supported by its location.

    Returns a dict with `level` (a geographic level, "no_match", "none" or
    "unevaluable"), `status` ("match", "negative" or "unevaluable") and
    `distance_km`, plus `candidate_level` and `geocoder_source` when the
    candidate was compared. Artworks that are not "depicted" make every
    candidate negative; unresolved cases are never forced to negative.
    """
    if min(exact_tolerance_km, neighborhood_tolerance_km, city_tolerance_km) < 0:
        raise ValueError("Geographic label tolerances must be non-negative.")
    annotations = record.get("annotations", {})
    place_status = annotations.get("place_status")
    if place_status == "undeterminable":
        return _unevaluable()
    if place_status != "depicted":
        # The candidate level is still needed: without it the evaluation
        # never scores these candidates and cannot count their false positives.
        return {
            "level": "none",
            "status": "negative",
            "distance_km": None,
            "candidate_level": _candidate_geographic_level(candidate_location),
            "geocoder_source": (candidate_location or {}).get("source"),
        }

    tolerances = (exact_tolerance_km, neighborhood_tolerance_km, city_tolerance_km)
    depicted_places = annotations.get("depicted_places") or []
    if len(depicted_places) > 1:
        return _label_against_several_targets(depicted_places, candidate_location, tolerances)
    return _label_against_target(annotations.get("depicted_place") or {}, candidate_location, tolerances)


def _with_target_hierarchies(record, nominatim_client, reverse_cache):
    """Return a copy of `record` whose depicted places carry `resolved_hierarchy`.

    The hierarchy comes from reverse-geocoding the annotated coordinates, so
    that region/country names are compared in the geocoder's language.
    """
    if nominatim_client is None or not hasattr(nominatim_client, "reverse"):
        return record
    annotations = record.get("annotations") or {}

    def resolve(place):
        """Add the reverse-geocoded hierarchy to one depicted place."""
        coordinates = _valid_coordinates(place or {})
        if coordinates is None or place.get("resolved_hierarchy"):
            return place
        if coordinates not in reverse_cache:
            reverse_cache[coordinates] = nominatim_client.reverse(*coordinates)
        location = reverse_cache[coordinates]
        if not location:
            return place
        return {**place, "resolved_hierarchy": location.get("hierarchy") or {}}

    updated = dict(annotations)
    if annotations.get("depicted_place"):
        updated["depicted_place"] = resolve(annotations["depicted_place"])
    if annotations.get("depicted_places"):
        updated["depicted_places"] = [resolve(place) for place in annotations["depicted_places"]]
    return {**record, "annotations": updated}


# ---------------------------------------------------------------------------
# Cross-validation groups
# ---------------------------------------------------------------------------

def _target_group_key(place):
    """Stable key of an annotated target (Wikidata, GeoNames, coordinates or name)."""
    wikidata_id = place.get("wikidata_id")
    if wikidata_id:
        return f"wikidata:{wikidata_id}"
    geoname_id = place.get("geonameid")
    if geoname_id:
        return f"geonames:{geoname_id}"
    coordinates = _valid_coordinates(place)
    if coordinates is not None:
        return (
            f"coordinates:{coordinates[0]:.4f},{coordinates[1]:.4f}:"
            f"{place.get('precision', 'unknown')}"
        )
    name = _normalize_place_name(place.get("name"))
    return f"name:{name}:{place.get('precision', 'unknown')}" if name else None


def _artwork_target_cv_groups(records):
    """Map each artwork id to a CV group joining artworks that share a target.

    Groups are the connected components of the artwork-target graph (a
    union-find), so that several views of the same monument never end up in
    both the training and the test fold.
    """
    parents = {}

    def find(item):
        """Root of `item`, with path compression."""
        parents.setdefault(item, item)
        if parents[item] != item:
            parents[item] = find(parents[item])
        return parents[item]

    def union(left, right):
        """Join the components of `left` and `right`."""
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    artwork_nodes = []
    for record in records:
        artwork_id = _artwork(record).get("id")
        artwork_node = f"artwork:{artwork_id}"
        find(artwork_node)
        artwork_nodes.append((artwork_id, artwork_node))
        annotations = record.get("annotations", {})
        targets = annotations.get("depicted_places") or [annotations.get("depicted_place")]
        for target in targets:
            target_key = _target_group_key(target) if target else None
            if target_key:
                union(artwork_node, f"target:{target_key}")

    return {artwork_id: find(artwork_node) for artwork_id, artwork_node in artwork_nodes}


# ---------------------------------------------------------------------------
# Training tables
# ---------------------------------------------------------------------------

def build_geographic_label_table(
    records,
    candidates_by_artwork,
    *,
    gazetteer_conn=None,
    nominatim_client=None,
    exact_tolerance_km=0.25,
    neighborhood_tolerance_km=2.0,
    city_tolerance_km=25.0,
    nli_scorer=None,
):
    """
    Build one row per (artwork, grouped candidate) with features and hierarchical label.

    The candidates of an artwork are geocoded jointly (they disambiguate
    each other); unresolved cases are labelled
    "unevaluable" instead of negative. `table.attrs` keeps the place_status
    and the CV group of every artwork, including artworks without candidates.
    With `nli_scorer` (data/nli.py), the NLI features are added.
    """
    rows = []
    alternatives_cache = {}
    reverse_cache = {}
    cv_groups = _artwork_target_cv_groups(records)
    for record in records:
        record = _with_target_hierarchies(record, nominatim_client, reverse_cache)
        artwork = _artwork(record)
        artwork_id = artwork.get("id")
        groups = list(group_candidates_by_place(candidates_by_artwork.get(artwork_id, [])).values())
        locations = _geocode_artwork(groups, alternatives_cache, gazetteer_conn, nominatim_client)
        for occurrences, location in zip(groups, locations):
            place_name = occurrences[0]["place"]
            label = geographic_candidate_label(
                record,
                location,
                exact_tolerance_km=exact_tolerance_km,
                neighborhood_tolerance_km=neighborhood_tolerance_km,
                city_tolerance_km=city_tolerance_km,
            )
            row = _hierarchical_candidate_features(occurrences, location, artwork, nli_scorer)
            row.update({
                "artwork_id": artwork_id,
                "cv_group": cv_groups.get(artwork_id, f"artwork:{artwork_id}"),
                "place_status": _place_status(record),
                "place": place_name,
                "label_level": label["level"],
                "label_status": label["status"],
                "distance_km": label.get("distance_km"),
                "candidate_level": label.get("candidate_level"),
                "geocoder_source": label.get("geocoder_source"),
                "candidate_geolocation": location,
            })
            rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["artwork_statuses"] = _artwork_statuses(records)
    table.attrs["artwork_cv_groups"] = cv_groups
    return table


def label_candidate(record, place_name, fuzzy_threshold=0.85):
    """
    Legacy binary label: 1 if `place_name` fuzzy-matches an annotated depicted place.

    Artworks that are not "depicted" (including "mentioned_only" and "none")
    make all their candidates negative, which provides hard negatives such as
    a creation place cited next to the real subject. "undeterminable"
    artworks are excluded upstream by `build_training_table`.
    """
    annotations = record.get("annotations", {})
    if annotations.get("place_status") != "depicted":
        return 0
    depicted_places = annotations.get("depicted_places") or [annotations.get("depicted_place") or {}]
    return int(any(
        fuzzy_match(place_name, depicted.get("name"), fuzzy_threshold)
        for depicted in depicted_places
    ))


def build_training_table(records, candidates_by_artwork, fuzzy_threshold=0.85):
    """Legacy table: one row per (artwork, grouped candidate) with name-based label."""
    rows = []
    for record in records:
        if _place_status(record) == "undeterminable":
            continue
        artwork_id = _artwork(record).get("id")
        groups = group_candidates_by_place(candidates_by_artwork.get(artwork_id, []))
        for occurrences in groups.values():
            place_name = occurrences[0]["place"]  # Original spelling and case.
            row = candidate_features(occurrences)
            row["artwork_id"] = artwork_id
            row["place"] = place_name
            row["label"] = label_candidate(record, place_name, fuzzy_threshold)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Legacy name-based model
# ---------------------------------------------------------------------------

def _best_threshold(labels, probabilities, minimum_recall=0.8):
    """
    Most precise threshold reaching `minimum_recall` on the precision-recall
    curve; if none reaches it, the threshold with the best F1.
    """
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    # The curve has one more point than thresholds (precision=1, recall=0).
    precision, recall = precision[:-1], recall[:-1]

    meets_target = recall >= minimum_recall
    if meets_target.any():
        candidate_idx = precision[meets_target].argmax()
        return float(thresholds[meets_target][candidate_idx])

    f1_scores = 2 * precision * recall / (precision + recall + 1e-9)
    return float(thresholds[f1_scores.argmax()])


def train_logistic_model(
    table,
    n_splits=5,
    random_state=42,
    regularization_values=(0.01, 0.1, 1.0, 10.0),
    minimum_recall=0.8,
):
    """
    Train the legacy name-based logistic regression.

    Cross-validation is grouped by artwork (StratifiedGroupKFold) so that
    candidates of one artwork never sit in both train and test. C is chosen
    by out-of-fold F1, the threshold on the out-of-fold probabilities, and
    the final model is refitted on all rows.

    Returns the model, chosen C and threshold, coefficients and out-of-fold
    metrics.
    """
    X = table[FEATURE_COLUMNS].values
    y = table["label"].values
    groups = table["artwork_id"].astype(str).values

    effective_splits = min(n_splits, len(set(groups)))
    if effective_splits < 2:
        raise ValueError("Au moins 2 œuvres distinctes sont nécessaires pour la validation croisée.")
    cv = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    best_C = None
    best_f1 = -1.0
    best_oof_probabilities = None
    for C in regularization_values:
        oof_probabilities = pd.Series(index=table.index, dtype=float)
        for train_idx, test_idx in cv.split(X, y, groups):
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
            clf.fit(X[train_idx], y[train_idx])
            oof_probabilities.iloc[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

        precision, recall, _ = precision_recall_curve(y, oof_probabilities.values)
        f1 = float((2 * precision * recall / (precision + recall + 1e-9)).max())
        if f1 > best_f1:
            best_f1, best_C = f1, C
            best_oof_probabilities = oof_probabilities.values.copy()

    # Threshold chosen on out-of-fold probabilities, not on a refit, to avoid
    # an optimistic threshold.
    threshold = _best_threshold(y, best_oof_probabilities, minimum_recall=minimum_recall)
    oof_predictions = best_oof_probabilities >= threshold
    true_positives = int(((oof_predictions == 1) & (y == 1)).sum())
    false_positives = int(((oof_predictions == 1) & (y == 0)).sum())
    false_negatives = int(((oof_predictions == 0) & (y == 1)).sum())
    true_negatives = int(((oof_predictions == 0) & (y == 0)).sum())
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)

    final_clf = LogisticRegression(C=best_C, class_weight="balanced", max_iter=1000)
    final_clf.fit(X, y)
    return {
        "model": final_clf,
        "feature_columns": FEATURE_COLUMNS,
        "C": best_C,
        "threshold": threshold,
        "coefficients": dict(zip(FEATURE_COLUMNS, final_clf.coef_[0].tolist())),
        "intercept": float(final_clf.intercept_[0]),
        "cv_metrics": {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "false_negatives": false_negatives,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        },
    }


def predict_with_model(records, candidates_by_artwork, model):
    """
    Apply the legacy model: for each artwork id, candidates sorted by probability.

    The output keeps the historical key "score_heuristique" so that
    `evaluate_binary_predictions` works unchanged.
    """
    clf = model["model"]
    feature_columns = model["feature_columns"]
    results = {}
    for record in records:
        artwork_id = _artwork(record).get("id")
        places = []
        for occurrences in group_candidates_by_place(candidates_by_artwork.get(artwork_id, [])).values():
            row = candidate_features(occurrences)
            probability = float(clf.predict_proba([[row[col] for col in feature_columns]])[0, 1])
            places.append({
                "place": occurrences[0]["place"],
                "score_heuristique": probability,
                "champs": sorted({c["field"] for c in occurrences}),
            })
        results[artwork_id] = sorted(places, key=lambda p: p["score_heuristique"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Hierarchical model: training
# ---------------------------------------------------------------------------

def _threshold_for_precision(
    labels,
    probabilities,
    groups,
    target_precision,
    minimum_predictions,
    minimum_prediction_groups,
    wilson_z=None,
):
    """Threshold with the best recall whose precision reaches the target.

    Only thresholds accepting at least `minimum_predictions` rows from
    `minimum_prediction_groups` CV groups are considered. With `wilson_z`,
    the lower bound of the Wilson interval of the precision (not the
    precision itself) must reach the target: the safety margin is then wide
    when few rows are accepted and narrow when many are. Returns the
    threshold with its statistics, or None if no threshold qualifies.
    """
    best = None
    for threshold in sorted(set(float(value) for value in probabilities), reverse=True):
        accepted = probabilities >= threshold
        prediction_count = int(accepted.sum())
        accepted_groups = len(set(groups[accepted]))
        if prediction_count < minimum_predictions or accepted_groups < minimum_prediction_groups:
            continue
        true_positives = int(((labels == 1) & accepted).sum())
        precision = true_positives / prediction_count
        if wilson_z is not None:
            if wilson_interval(true_positives, prediction_count, z=wilson_z)[0] < target_precision:
                continue
        elif precision < target_precision:
            continue
        candidate = {
            "threshold": threshold,
            "precision": precision,
            "recall": true_positives / int((labels == 1).sum()),
            "support": prediction_count,
            "prediction_groups": accepted_groups,
            "true_positives": true_positives,
            "false_positives": prediction_count - true_positives,
        }
        rank = (candidate["recall"], candidate["precision"], candidate["threshold"])
        if best is None or rank > (best["recall"], best["precision"], best["threshold"]):
            best = candidate
    return best


def _abstaining_level(status, target_precision, **details):
    """Per-level entry of a level that does not predict."""
    return {"status": status, "target_precision": target_precision, **details, "model": None, "threshold": None}


class FoldAverageClassifier:
    """Average of the classifiers fitted on the inner CV folds.

    The threshold of a level is tuned on the out-of-fold probabilities of
    these classifiers; predicting with their average keeps new artworks on
    the same probability scale. A classifier refitted on all rows sees more
    data and gives sharper probabilities than the ones the threshold was
    tuned on.
    """

    def __init__(self, classifiers):
        self.classifiers = list(classifiers)

    def predict_proba(self, X):
        """Mean of the fold classifiers' probabilities."""
        return np.mean([classifier.predict_proba(X) for classifier in self.classifiers], axis=0)


def _best_regularization(
    X, labels, groups, n_splits, random_state, regularization_values, threshold_options, inner_repeats=1
):
    """Try each C with grouped CV and keep the one whose precision-constrained threshold has the best recall.

    With `inner_repeats` > 1, the inner CV is repeated with seeds
    random_state, random_state + 1, ...: each row's out-of-fold probability
    is the mean over the repeats, which smooths the precision curve the
    threshold is read from. The fold classifiers are returned with the best C.
    """
    best = None
    for C in regularization_values:
        oof_sum = np.zeros(len(labels))
        oof_count = np.zeros(len(labels))
        classifiers = []
        try:
            for repeat in range(inner_repeats):
                cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state + repeat)
                for train_idx, test_idx in cv.split(X, labels, groups):
                    classifier = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
                    classifier.fit(X[train_idx], labels[train_idx])
                    oof_sum[test_idx] += classifier.predict_proba(X[test_idx])[:, 1]
                    oof_count[test_idx] += 1
                    classifiers.append(classifier)
        except ValueError:
            continue
        if (oof_count == 0).any():
            continue
        oof = oof_sum / oof_count
        selected = _threshold_for_precision(labels, oof, groups, **threshold_options)
        if selected is None:
            continue
        candidate = {**selected, "C": C, "oof_probabilities": oof, "fold_classifiers": classifiers}
        rank = (candidate["recall"], candidate["precision"], -candidate["false_positives"])
        if best is None or rank > (best["recall"], best["precision"], -best["false_positives"]):
            best = candidate
    return best


def _fit_level(level, matrix, statuses, label_levels, groups, target_precision, options):
    """Train the classifier of one level, or explain why the level abstains.

    The threshold is chosen for `target_precision` + options["threshold_margin"]
    (at most 0.99): thresholds tuned on the training folds lose about 0.05
    of precision on new artworks (outer CV, 2026-11-05).
    """
    threshold_target = min(0.99, target_precision + options.get("threshold_margin", 0.0))
    positive_levels = _levels_up_to(level)
    row_indices = np.flatnonzero((statuses == "negative") | (statuses == "match"))
    level_labels = np.asarray([
        int(statuses[index] == "match" and label_levels[index] in positive_levels)
        for index in row_indices
    ])
    level_groups = groups[row_indices]
    positive_group_count = len(set(level_groups[level_labels == 1]))
    negative_group_count = len(set(level_groups[level_labels == 0]))

    if positive_group_count < options["minimum_positive_groups"]:
        return _abstaining_level(
            "insufficient_positive_groups",
            target_precision,
            positive_groups=positive_group_count,
            minimum_positive_groups=options["minimum_positive_groups"],
        )
    if negative_group_count < 2:
        return _abstaining_level("insufficient_negative_groups", target_precision, negative_groups=negative_group_count)
    n_level_splits = min(options["n_splits"], positive_group_count, negative_group_count)
    if n_level_splits < 2:
        return _abstaining_level("insufficient_cv_groups", target_precision)

    X = matrix[row_indices]
    best = _best_regularization(
        X,
        level_labels,
        level_groups,
        n_level_splits,
        options["random_state"],
        options["regularization_values"],
        {
            "target_precision": threshold_target,
            "minimum_predictions": options["minimum_predictions"],
            "minimum_prediction_groups": options["minimum_prediction_groups"],
            "wilson_z": options.get("wilson_z"),
        },
        inner_repeats=options.get("inner_repeats", 1),
    )
    if best is None:
        return _abstaining_level(
            "precision_target_unmet",
            target_precision,
            positive_groups=positive_group_count,
            negative_groups=negative_group_count,
        )

    if options.get("prediction_model", "refit") == "fold_average":
        final_classifier = FoldAverageClassifier(best["fold_classifiers"])
    else:
        final_classifier = LogisticRegression(C=best["C"], class_weight="balanced", max_iter=1000)
        final_classifier.fit(X, level_labels)
    return {
        "status": "active",
        "model": final_classifier,
        "C": best["C"],
        "threshold": best["threshold"],
        "target_precision": target_precision,
        "threshold_target": threshold_target,
        "oof_precision": best["precision"],
        "oof_recall": best["recall"],
        "oof_support": best["support"],
        "oof_prediction_groups": best["prediction_groups"],
        "positive_groups": positive_group_count,
        "negative_groups": negative_group_count,
        "cv_splits": n_level_splits,
        "false_positives": best["false_positives"],
        "true_positives": best["true_positives"],
        # Used below for the work-level metrics, then removed.
        "oof_row_indices": row_indices.tolist(),
        "oof_probabilities": best["oof_probabilities"].tolist(),
    }


class LevelView:
    """One level of a pooled classifier: appends the level encoding before predicting."""

    def __init__(self, classifier, level):
        self.classifier = classifier
        self.level = level

    def predict_proba(self, X):
        """Probability that the candidate is right at this level (or a finer one)."""
        X = np.asarray(X, dtype=float)
        return self.classifier.predict_proba(_with_level_encoding(X, self.level))


def _with_level_encoding(X, level):
    """Features + one-hot level + features scaled by the level's coarseness (0 exact .. 1 country)."""
    one_hot = np.zeros((len(X), len(GEOGRAPHIC_LEVELS)))
    one_hot[:, GEOGRAPHIC_LEVELS.index(level)] = 1.0
    coarseness = GEOGRAPHIC_LEVELS.index(level) / (len(GEOGRAPHIC_LEVELS) - 1)
    return np.hstack([X, one_hot, X * coarseness])


def _fit_pooled_levels(matrix, statuses, label_levels, groups, target_precisions, options):
    """Fit one classifier shared by every level, with a threshold per level.

    The rows of every level are stacked, each with its level encoding
    (_with_level_encoding), so that the fine levels, which have few
    positives, borrow the weights learnt on the coarse ones. The inner CV
    keeps all the stacked rows of a CV group in the same fold. Each level
    then gets its own threshold, read from its out-of-fold probabilities
    exactly as in _fit_level; the shared C is the one with the most true
    positives over the levels that reach their target.
    """
    per_level = {}
    blocks = []
    for level in GEOGRAPHIC_LEVELS:
        target_precision = float(target_precisions[level])
        positive_levels = _levels_up_to(level)
        row_indices = np.flatnonzero((statuses == "negative") | (statuses == "match"))
        labels = np.asarray([
            int(statuses[index] == "match" and label_levels[index] in positive_levels) for index in row_indices
        ])
        level_groups = groups[row_indices]
        positive_group_count = len(set(level_groups[labels == 1]))
        negative_group_count = len(set(level_groups[labels == 0]))
        if positive_group_count < options["minimum_positive_groups"]:
            per_level[level] = _abstaining_level(
                "insufficient_positive_groups", target_precision,
                positive_groups=positive_group_count, minimum_positive_groups=options["minimum_positive_groups"],
            )
            continue
        if negative_group_count < 2:
            per_level[level] = _abstaining_level(
                "insufficient_negative_groups", target_precision, negative_groups=negative_group_count
            )
            continue
        blocks.append({
            "level": level, "rows": row_indices, "labels": labels, "groups": level_groups,
            "target_precision": target_precision,
            "threshold_target": min(0.99, target_precision + options.get("threshold_margin", 0.0)),
            "positive_groups": positive_group_count, "negative_groups": negative_group_count,
        })
    if not blocks:
        return per_level

    X = np.vstack([_with_level_encoding(matrix[block["rows"]], block["level"]) for block in blocks])
    y = np.concatenate([block["labels"] for block in blocks])
    stacked_groups = np.concatenate([block["groups"] for block in blocks])
    offsets = np.cumsum([0] + [len(block["rows"]) for block in blocks])
    n_splits = min(options["n_splits"], len(set(stacked_groups[y == 1])), len(set(stacked_groups[y == 0])))
    best = None
    for C in options["regularization_values"]:
        oof_sum = np.zeros(len(y))
        oof_count = np.zeros(len(y))
        classifiers = []
        for repeat in range(options.get("inner_repeats", 1)):
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=options["random_state"] + repeat)
            for train_idx, test_idx in cv.split(X, y, stacked_groups):
                classifier = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
                classifier.fit(X[train_idx], y[train_idx])
                oof_sum[test_idx] += classifier.predict_proba(X[test_idx])[:, 1]
                oof_count[test_idx] += 1
                classifiers.append(classifier)
        if (oof_count == 0).any():
            continue
        oof = oof_sum / oof_count
        selections = {}
        for block, start, stop in zip(blocks, offsets[:-1], offsets[1:]):
            selections[block["level"]] = _threshold_for_precision(
                block["labels"], oof[start:stop], block["groups"],
                target_precision=block["threshold_target"],
                minimum_predictions=options["minimum_predictions"],
                minimum_prediction_groups=options["minimum_prediction_groups"],
                wilson_z=options.get("wilson_z"),
            )
        found = [selection for selection in selections.values() if selection]
        rank = (sum(s["true_positives"] for s in found), -sum(s["false_positives"] for s in found))
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "C": C, "oof": oof, "selections": selections, "classifiers": classifiers}

    shared = None
    if best is not None:
        if options.get("prediction_model", "refit") == "fold_average":
            shared = FoldAverageClassifier(best["classifiers"])
        else:
            shared = LogisticRegression(C=best["C"], class_weight="balanced", max_iter=2000).fit(X, y)
    for block, start, stop in zip(blocks, offsets[:-1], offsets[1:]):
        level = block["level"]
        selected = best["selections"][level] if best else None
        if selected is None:
            per_level[level] = _abstaining_level(
                "precision_target_unmet", block["target_precision"],
                positive_groups=block["positive_groups"], negative_groups=block["negative_groups"],
            )
            continue
        per_level[level] = {
            "status": "active",
            "model": LevelView(shared, level),
            "C": best["C"],
            "threshold": selected["threshold"],
            "target_precision": block["target_precision"],
            "threshold_target": block["threshold_target"],
            "oof_precision": selected["precision"],
            "oof_recall": selected["recall"],
            "oof_support": selected["support"],
            "oof_prediction_groups": selected["prediction_groups"],
            "positive_groups": block["positive_groups"],
            "negative_groups": block["negative_groups"],
            "cv_splits": n_splits,
            "false_positives": selected["false_positives"],
            "true_positives": selected["true_positives"],
            "pooled": True,
            "oof_row_indices": block["rows"].tolist(),
            "oof_probabilities": best["oof"][start:stop].tolist(),
        }
    return {level: per_level[level] for level in GEOGRAPHIC_LEVELS}


def train_hierarchical_model(
    table,
    *,
    n_splits=5,
    random_state=42,
    regularization_values=(0.1, 1.0, 10.0),
    target_precisions=None,
    minimum_recall=0.5,
    minimum_positive_groups=5,
    minimum_prediction_groups=5,
    minimum_predictions=5,
    feature_columns=None,
    threshold_margin=0.0,
    prediction_model="refit",
    inner_repeats=1,
    wilson_z=None,
    pooled_levels=False,
    extra_feature_columns=None,
    extra_feature_levels=None,
):
    """Fit one grouped-CV classifier per geographic precision level.

    The classifier of a level treats as positive every candidate matching at
    that level or a more specific one. Thresholds are chosen only when
    out-of-fold decisions meet the requested empirical precision and support
    floors. Under-supported levels abstain.

    `feature_columns` defaults to GEOGRAPHIC_FEATURE_COLUMNS; other lists are
    used to compare feature sets (scripts/compare_feature_sets.py).

    Threshold stability options (scripts/compare_tables.py):
    - `prediction_model`: "refit" fits a final classifier on all rows;
      "fold_average" predicts with the mean of the inner fold classifiers,
      whose out-of-fold probabilities set the threshold (FoldAverageClassifier).
    - `inner_repeats`: number of inner CV partitions averaged per row.
    - `wilson_z`: the threshold must bring the lower Wilson bound of the
      precision (not the precision) to target + threshold_margin.
    - `pooled_levels`: one classifier shared by all levels, with the level
      as a feature and a threshold per level (_fit_pooled_levels).

    Hybrid model (`extra_feature_columns` + `extra_feature_levels`): two
    models are trained, one on `feature_columns` and one on `feature_columns`
    + `extra_feature_columns`; the levels of `extra_feature_levels` take the
    second, the others the first. Used for the LLM features
    (data/llm_places.LLM_FEATURE_COLUMNS), which help the city and exact
    levels but lower the country level. Each level records the columns it
    reads in `feature_columns` (see _level_columns).
    """
    if extra_feature_columns:
        options = dict(
            n_splits=n_splits, random_state=random_state, regularization_values=regularization_values,
            target_precisions=target_precisions, minimum_recall=minimum_recall,
            minimum_positive_groups=minimum_positive_groups, minimum_prediction_groups=minimum_prediction_groups,
            minimum_predictions=minimum_predictions, threshold_margin=threshold_margin,
            prediction_model=prediction_model, inner_repeats=inner_repeats, wilson_z=wilson_z,
            pooled_levels=pooled_levels,
        )
        base_columns = list(feature_columns or GEOGRAPHIC_FEATURE_COLUMNS)
        extended_columns = base_columns + [column for column in extra_feature_columns if column not in base_columns]
        hybrid_levels = set(extra_feature_levels or GEOGRAPHIC_LEVELS)
        model = train_hierarchical_model(table, feature_columns=base_columns, **options)
        extended = train_hierarchical_model(table, feature_columns=extended_columns, **options)
        for level in GEOGRAPHIC_LEVELS:
            if level in hybrid_levels:
                model["levels"][level] = {**extended["levels"][level], "feature_columns": extended_columns}
            else:
                model["levels"][level]["feature_columns"] = base_columns
        model["feature_columns"] = extended_columns
        model["extra_feature_levels"] = [level for level in GEOGRAPHIC_LEVELS if level in hybrid_levels]
        model["active_levels"] = [
            level for level in GEOGRAPHIC_LEVELS if model["levels"][level]["status"] == "active"
        ]
        # threshold_tuning_work_metrics stays the base model's (indicative only).
        return model
    if table.empty:
        raise ValueError("Geographic label table is empty.")
    target_precisions = target_precisions or GEOGRAPHIC_TARGET_PRECISION
    requested_columns = list(feature_columns or GEOGRAPHIC_FEATURE_COLUMNS)
    feature_columns = [column for column in requested_columns if column in table.columns]
    if len(feature_columns) != len(requested_columns):
        missing = sorted(set(requested_columns) - set(feature_columns))
        raise ValueError(f"Missing geographic model features: {missing}")

    matrix = table[feature_columns].fillna(0).to_numpy(dtype=float)
    statuses = table["label_status"].to_numpy()
    label_levels = table["label_level"].to_numpy()
    groups = table["cv_group"].astype(str).to_numpy()
    options = {
        "n_splits": n_splits,
        "random_state": random_state,
        "regularization_values": regularization_values,
        "minimum_positive_groups": minimum_positive_groups,
        "minimum_prediction_groups": minimum_prediction_groups,
        "minimum_predictions": minimum_predictions,
        "threshold_margin": threshold_margin,
        "prediction_model": prediction_model,
        "inner_repeats": inner_repeats,
        "wilson_z": wilson_z,
    }
    if pooled_levels:
        per_level = _fit_pooled_levels(matrix, statuses, label_levels, groups, target_precisions, options)
    else:
        per_level = {
            level: _fit_level(
                level, matrix, statuses, label_levels, groups, float(target_precisions[level]), options
            )
            for level in GEOGRAPHIC_LEVELS
        }

    active_levels = [level for level in GEOGRAPHIC_LEVELS if per_level[level]["status"] == "active"]
    model_bundle = {
        "model_type": "hierarchical_geographic_logistic_regression",
        "model_version": 1,
        "feature_columns": feature_columns,
        "levels": per_level,
        "specificity_order": GEOGRAPHIC_LEVELS,
        "target_precisions": dict(target_precisions),
        "threshold_margin": threshold_margin,
        "prediction_model": prediction_model,
        "inner_repeats": inner_repeats,
        "wilson_z": wilson_z,
        "pooled_levels": pooled_levels,
        "minimum_work_recall": minimum_recall,
        "minimum_positive_groups": minimum_positive_groups,
        "minimum_prediction_groups": minimum_prediction_groups,
        "active_levels": active_levels,
        "cv_grouping": "connected_artwork_and_target_entities",
        "cv_metrics_are_threshold_tuning_estimates": True,
    }
    oof_scores_by_row = defaultdict(dict)
    for level in active_levels:
        level_model = per_level[level]
        for row_index, probability in zip(level_model["oof_row_indices"], level_model["oof_probabilities"]):
            oof_scores_by_row[row_index][level] = probability
    model_bundle["threshold_tuning_work_metrics"] = evaluate_hierarchical_work_predictions(
        table,
        oof_scores_by_row,
        per_level,
        _SPECIFICITY,
        records=table.attrs.get("artwork_statuses"),
    )
    model_bundle["minimum_work_recall_met"] = (
        model_bundle["threshold_tuning_work_metrics"]["recall"] >= minimum_recall
    )
    for level_model in per_level.values():
        level_model.pop("oof_row_indices", None)
        level_model.pop("oof_probabilities", None)
    return model_bundle


# ---------------------------------------------------------------------------
# Hierarchical model: evaluation
# ---------------------------------------------------------------------------

def _select_hierarchical_level(candidate_level, level_scores, levels, specificity):
    """Most specific active level whose threshold is crossed for this candidate, or None.

    A level coarser than the candidate's own level can be chosen (a building
    can be predicted at city level), never a finer one.
    """
    candidate_level_rank = specificity.get(candidate_level)
    if candidate_level_rank is None:
        return None
    decisions = []
    for level, probability in level_scores.items():
        level_model = levels[level]
        if level_model["status"] != "active" or candidate_level_rank > specificity[level]:
            continue
        if probability >= level_model["threshold"]:
            decisions.append((specificity[level], -probability, level))
    return min(decisions)[2] if decisions else None


def evaluate_hierarchical_work_predictions(
    table,
    scores_by_row,
    levels,
    specificity,
    records=None,
):
    """Compute correct-location precision/recall for one hierarchical choice per artwork.

    `records` may be a list of records, a precomputed {artwork_id: place_status}
    dict or None (statuses then come from the table). A depicted artwork
    predicted at the wrong place counts as both a false positive and a false
    negative ("mislocated"). "undeterminable" artworks are left out: no
    decision about them can be judged right or wrong.

    `decisions_by_level` counts the artworks published at each level and
    how many are right there: the precision of what each level actually
    publishes, unlike the candidate-level counts of _count_level_decisions.
    """
    rows_by_artwork = defaultdict(list)
    for row_index, row in table.iterrows():
        rows_by_artwork[row["artwork_id"]].append((row_index, row))

    if isinstance(records, dict):
        artwork_statuses = records
    elif records is None:
        artwork_statuses = {row["artwork_id"]: row.get("place_status") for _, row in table.iterrows()}
    else:
        artwork_statuses = _artwork_statuses(records)

    true_positives = false_positives = true_negatives = false_negatives = 0
    mislocated_count = 0
    evaluated_artworks = 0
    decisions_by_level = {level: {"predictions": 0, "true_positives": 0} for level in specificity}
    for artwork_id, actual_status in artwork_statuses.items():
        if actual_status == "undeterminable":
            continue
        evaluated_artworks += 1
        decisions = []
        for row_index, row in rows_by_artwork.get(artwork_id, []):
            row_scores = scores_by_row.get(row_index, {})
            selected_level = _select_hierarchical_level(row.get("candidate_level"), row_scores, levels, specificity)
            if selected_level is None:
                continue
            actual_level = row.get("label_level")
            correct_at_level = (
                row.get("label_status") == "match"
                and actual_level in specificity
                and specificity[actual_level] <= specificity[selected_level]
            )
            decisions.append(
                (specificity[selected_level], -row_scores[selected_level], correct_at_level, selected_level)
            )

        selected = min(decisions) if decisions else None
        actual_depicted = actual_status == "depicted"
        predicted = selected is not None
        if predicted:
            decisions_by_level[selected[3]]["predictions"] += 1
            decisions_by_level[selected[3]]["true_positives"] += int(actual_depicted and selected[2])
        if actual_depicted and predicted and selected[2]:
            true_positives += 1
        elif actual_depicted:
            false_negatives += 1
            if predicted:
                false_positives += 1
                mislocated_count += 1
        elif predicted:
            false_positives += 1
        else:
            true_negatives += 1

    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
        "mislocated_count": mislocated_count,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "accuracy": _ratio(true_positives + true_negatives, evaluated_artworks),
        "artwork_count": evaluated_artworks,
        "depicted_artwork_count": true_positives + false_negatives,
        "decisions_by_level": decisions_by_level,
        "metrics_are_threshold_tuning_estimates": True,
    }


def _level_columns(model, level_model):
    """Indices, in model["feature_columns"], of the columns a level reads (all of them by default).

    Hybrid models (train_hierarchical_model extra_feature_columns) give
    some levels fewer columns than the model's full list.
    """
    model_columns = list(model.get("feature_columns", GEOGRAPHIC_FEATURE_COLUMNS))
    level_columns = level_model.get("feature_columns")
    if not level_columns:
        return slice(None)
    return [model_columns.index(column) for column in level_columns]


def _score_rows(model, table):
    """Score every row of `table` with each active level compatible with its candidate level."""
    scores_by_row = defaultdict(dict)
    if table.empty:
        return scores_by_row
    feature_columns = model.get("feature_columns", GEOGRAPHIC_FEATURE_COLUMNS)
    matrix = table[feature_columns].fillna(0).to_numpy(dtype=float)
    columns_by_level = {level: _level_columns(model, entry) for level, entry in model["levels"].items()}
    for row_position, (_, row) in enumerate(table.iterrows()):
        candidate_level = row.get("candidate_level")
        if candidate_level not in _SPECIFICITY:
            continue
        for level, level_model in model["levels"].items():
            if level_model["status"] != "active" or _SPECIFICITY[candidate_level] > _SPECIFICITY[level]:
                continue
            scores_by_row[row_position][level] = float(
                level_model["model"].predict_proba(
                    matrix[row_position:row_position + 1][:, columns_by_level[level]]
                )[0][1]
            )
    return scores_by_row


def _count_level_decisions(level_totals, level_prediction_groups, model, table, scores_by_row):
    """Add the candidate-level confusion counts of one test fold, per level."""
    for row_position, (_, row) in enumerate(table.iterrows()):
        if row.get("label_status") == "unevaluable":
            continue
        for level, probability in scores_by_row.get(row_position, {}).items():
            counts = level_totals[level]
            actual_positive = (
                row.get("label_status") == "match" and row.get("label_level") in _levels_up_to(level)
            )
            predicted_positive = probability >= model["levels"][level]["threshold"]
            counts["evaluated"] += 1
            if actual_positive:
                counts["actual_positives"] += 1
            if predicted_positive:
                counts["predictions"] += 1
                level_prediction_groups[level].add(str(row.get("cv_group")))
                counts["true_positives" if actual_positive else "false_positives"] += 1
            elif actual_positive:
                counts["false_negatives"] += 1


def evaluate_hierarchical_grouped_cv(
    records,
    table,
    *,
    n_splits=5,
    random_state=42,
    training_options=None,
    shuffle_seed=None,
    fold_callback=None,
):
    """Evaluate a full level/threshold selection process on outer grouped folds.

    `fold_callback(test_table, scores_by_row, model)`, if given, is called
    for every outer fold: it receives the out-of-fold scores of the test
    artworks (used by scripts/export_comparison_package.py to export one
    honest prediction per artwork).

    Without `shuffle_seed`, the folds come from GroupKFold, which always
    splits the same way. With a seed, stable_group_folds spreads the
    groups: each seed gives another partition (see evaluate_repeated_grouped_cv).

    For each outer fold, `train_hierarchical_model` (thresholds included) is
    fitted on the training artworks only and applied to the test artworks.
    Artworks of TRAIN_ONLY_STRATA are never tested: they join the training
    artworks of every fold whose test artworks share none of their CV groups.
    Returns work-level metrics and, per level, the candidate-level precision
    used to decide which levels are deployable.
    """
    artwork_statuses = _artwork_statuses(records)
    artwork_groups = table.attrs.get("artwork_cv_groups") or _artwork_target_cv_groups(records)
    train_only_ids = _train_only_artwork_ids(records) & set(artwork_statuses)
    artwork_ids = [artwork_id for artwork_id in artwork_statuses if artwork_id not in train_only_ids]
    group_values = [str(artwork_groups.get(artwork_id, f"artwork:{artwork_id}")) for artwork_id in artwork_ids]
    effective_splits = min(n_splits, len(set(group_values)))
    if effective_splits < 2:
        raise ValueError("At least two geographic CV groups are required.")

    y = np.asarray([int(artwork_statuses[artwork_id] == "depicted") for artwork_id in artwork_ids])
    if shuffle_seed is None:
        splits = GroupKFold(n_splits=effective_splits).split(np.zeros(len(artwork_ids)), y, group_values)
    else:
        splits = stable_group_folds(artwork_ids, group_values, effective_splits, shuffle_seed)
    totals = Counter()
    level_totals = {level: Counter() for level in GEOGRAPHIC_LEVELS}
    level_prediction_groups = {level: set() for level in GEOGRAPHIC_LEVELS}
    decision_totals = {level: Counter() for level in GEOGRAPHIC_LEVELS}
    folds = []
    training_options = training_options or {}

    for fold_number, (train_work_idx, test_work_idx) in enumerate(splits, start=1):
        test_ids = {artwork_ids[index] for index in test_work_idx}
        test_groups = {artwork_groups.get(artwork_id, f"artwork:{artwork_id}") for artwork_id in test_ids}
        added_train_only = {
            artwork_id for artwork_id in train_only_ids
            if artwork_groups.get(artwork_id, f"artwork:{artwork_id}") not in test_groups
        }
        train_ids = {artwork_ids[index] for index in train_work_idx} | added_train_only
        train_table = table[table["artwork_id"].isin(train_ids)].reset_index(drop=True)
        test_table = table[table["artwork_id"].isin(test_ids)].reset_index(drop=True)
        train_table.attrs["artwork_statuses"] = {
            artwork_id: artwork_statuses[artwork_id] for artwork_id in train_ids
        }
        train_table.attrs["artwork_cv_groups"] = {
            artwork_id: artwork_groups.get(artwork_id, f"artwork:{artwork_id}")
            for artwork_id in train_ids
        }

        if train_table.empty:
            model = {
                "levels": {
                    level: {"status": "no_training_rows", "threshold": None}
                    for level in GEOGRAPHIC_LEVELS
                },
                "specificity_order": GEOGRAPHIC_LEVELS,
            }
        else:
            model = train_hierarchical_model(train_table, **training_options)

        scores_by_row = _score_rows(model, test_table)
        if fold_callback is not None:
            fold_callback(test_table, scores_by_row, model)
        metrics = evaluate_hierarchical_work_predictions(
            test_table,
            scores_by_row,
            model["levels"],
            _SPECIFICITY,
            records={artwork_id: artwork_statuses[artwork_id] for artwork_id in test_ids},
        )
        _count_level_decisions(level_totals, level_prediction_groups, model, test_table, scores_by_row)
        for level, counts in metrics["decisions_by_level"].items():
            decision_totals[level]["predictions"] += counts["predictions"]
            decision_totals[level]["true_positives"] += counts["true_positives"]
        for metric in (
            "true_positives",
            "false_positives",
            "true_negatives",
            "false_negatives",
            "mislocated_count",
            "artwork_count",
            "depicted_artwork_count",
        ):
            totals[metric] += metrics[metric]
        folds.append({
            "fold": fold_number,
            "test_artworks": len(test_ids),
            "test_artwork_ids": sorted(str(artwork_id) for artwork_id in test_ids),
            "train_only_artworks": len(added_train_only),
            "active_levels": [
                level for level in GEOGRAPHIC_LEVELS if model["levels"][level]["status"] == "active"
            ],
            "metrics": metrics,
        })

    tp = totals["true_positives"]
    fp = totals["false_positives"]
    fn = totals["false_negatives"]
    tn = totals["true_negatives"]
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    per_level = {}
    for level, counts in level_totals.items():
        predictions = counts["predictions"]
        actual_positives = counts["actual_positives"]
        true_positives = counts["true_positives"]
        per_level[level] = {
            "precision": true_positives / predictions if predictions else None,
            "recall": true_positives / actual_positives if actual_positives else None,
            "true_positives": true_positives,
            "false_positives": counts["false_positives"],
            "false_negatives": counts["false_negatives"],
            "predictions": predictions,
            "prediction_groups": len(level_prediction_groups[level]),
            "evaluated_candidates": counts["evaluated"],
        }
    return {
        "fold_count": effective_splits,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "mislocated_count": totals["mislocated_count"],
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "accuracy": _ratio(tp + tn, totals["artwork_count"]),
        "artwork_count": totals["artwork_count"],
        "depicted_artwork_count": totals["depicted_artwork_count"],
        "train_only_artwork_count": len(train_only_ids),
        "metrics_by_level": per_level,
        "decisions_by_level": {
            level: {
                "predictions": counts["predictions"],
                "true_positives": counts["true_positives"],
                "false_positives": counts["predictions"] - counts["true_positives"],
                "precision": counts["true_positives"] / counts["predictions"] if counts["predictions"] else None,
            }
            for level, counts in decision_totals.items()
        },
        "grouping": "connected_artwork_and_target_entities",
        "thresholds_tuned_inside_outer_training_folds": True,
        "shuffle_seed": shuffle_seed,
        "folds": folds,
    }


def stable_group_folds(artwork_ids, group_values, n_splits, seed):
    """Outer folds that depend only on the seed and on each group's members.

    A group goes to the fold given by a hash of the seed and of its smallest
    artwork id. Unlike a shuffled StratifiedGroupKFold, adding, removing or
    merging a group (a geocoding fix joining two views of one monument) only
    moves the artworks of that group: two tables differing by a few labels
    are evaluated on the same partitions, so their metrics can be paired.
    Returns (train_indices, test_indices) pairs, one per non-empty fold.
    """
    members = {}
    for artwork_id, group in zip(artwork_ids, group_values):
        members.setdefault(group, []).append(str(artwork_id))
    group_fold = {
        group: int(hashlib.sha1(f"{seed}:{min(ids)}".encode("utf-8")).hexdigest(), 16) % n_splits
        for group, ids in members.items()
    }
    folds = np.asarray([group_fold[group] for group in group_values])
    return [
        (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
        for fold in range(n_splits)
        if (folds == fold).any() and (folds != fold).any()
    ]


def _mean_and_std(values):
    """Mean and standard deviation of the non-missing values, (None, None) if there are none."""
    values = [value for value in values if value is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values))


def evaluate_repeated_grouped_cv(records, table, *, repeats=10, n_jobs=1, n_splits=5, training_options=None):
    """Repeat the outer grouped CV on `repeats` shuffled partitions (seeds 0..repeats-1).

    A single partition gives one draw of the metrics: moving a few artworks
    from one fold to another can change a threshold and the recall by
    several points. The spread over partitions tells which differences
    between two models are larger than this noise. Runs are independent and
    executed in parallel with `n_jobs`.
    """
    runs = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_hierarchical_grouped_cv)(
            records, table, n_splits=n_splits, training_options=training_options, shuffle_seed=seed,
        )
        for seed in range(repeats)
    )
    summary = {}
    for metric in ("precision", "recall", "true_positives", "false_positives"):
        summary[metric] = _mean_and_std([run[metric] for run in runs])
    per_level = {}
    for level in GEOGRAPHIC_LEVELS:
        level_runs = [run["metrics_by_level"][level] for run in runs]
        true_positives = sum(level_run["true_positives"] for level_run in level_runs)
        predictions = sum(level_run["predictions"] for level_run in level_runs)
        per_level[level] = {
            "precision": _mean_and_std([level_run["precision"] for level_run in level_runs]),
            "predictions": _mean_and_std([level_run["predictions"] for level_run in level_runs]),
            "pooled_precision": true_positives / predictions if predictions else None,
            "runs_with_predictions": sum(1 for level_run in level_runs if level_run["predictions"]),
        }
    return {
        "repeats": repeats,
        "summary": summary,
        "metrics_by_level": per_level,
        "runs": [{key: value for key, value in run.items() if key != "folds"} for run in runs],
    }


# ---------------------------------------------------------------------------
# Hierarchical model: prediction
# ---------------------------------------------------------------------------

def _level_confidence(level_model):
    """Measured precision of a level, attached to each of its predictions.

    Models validated on repeated partitions (run_pipeline.deployable_levels)
    give the precision pooled over every partition and its 95 % Wilson
    interval; older models fall back to the single outer partition, then to
    the threshold-tuning estimate.
    """
    summary = level_model.get("repeated_cv_summary")
    if summary and summary.get("pooled_precision") is not None:
        low, high = summary["pooled_precision_interval"]
        return {
            "confidence": summary["pooled_precision"],
            "confidence_interval": [low, high],
            "confidence_basis": "repeated_outer_grouped_cv_pooled_precision",
            "confidence_support": round(summary["predictions_per_partition"] * summary["partitions"]),
        }
    return {
        "confidence": level_model.get("outer_cv_precision", level_model.get("oof_precision")),
        "confidence_interval": list(level_model.get("outer_cv_precision_interval") or [None, None]),
        "confidence_basis": "outer_grouped_cv_empirical_precision",
        "confidence_support": level_model.get("outer_cv_prediction_groups", level_model.get("oof_prediction_groups")),
    }


def _level_decisions(feature_row, candidate_level, model, specificity):
    """Score a candidate with every usable level.

    Returns (level_scores, decisions): the probability of each deployable
    level compatible with the candidate's level, and the levels whose
    threshold is crossed, most specific first.
    """
    level_scores = {}
    decisions = []
    candidate_level_rank = specificity.get(candidate_level)
    if candidate_level_rank is None:
        return level_scores, decisions
    deployable_levels = model.get("deployable_levels")
    for level in model["specificity_order"]:
        level_model = model["levels"][level]
        if level_model["status"] != "active":
            continue
        if deployable_levels is not None and level not in deployable_levels:
            continue
        if candidate_level_rank > specificity[level]:
            continue
        probability = float(
            level_model["model"].predict_proba(feature_row[:, _level_columns(model, level_model)])[0][1]
        )
        level_scores[level] = probability
        if probability >= level_model["threshold"]:
            decisions.append({
                "level": level,
                "model_score": probability,
                **_level_confidence(level_model),
                "target_precision": level_model["target_precision"],
                "threshold": level_model["threshold"],
            })
    decisions.sort(key=lambda decision: (specificity[decision["level"]], -decision["model_score"]))
    return level_scores, decisions


def model_uses_nli(model):
    """True if a saved hierarchical model needs the NLI features (models up to v4 do not)."""
    return bool(set(model.get("feature_columns") or []) & set(NLI_FEATURE_COLUMNS))


def model_uses_llm(model):
    """True if a saved hierarchical model reads the LLM features (hybrid models, data/llm_places.py)."""
    return bool(set(model.get("feature_columns") or []) & set(LLM_FEATURE_COLUMNS))


def model_uses_llm_candidates(model):
    """True if a saved model was trained with the LLM's confirmed places as candidates (data/llm_candidates.py)."""
    return LLM_VERIFIED_COLUMN in (model.get("feature_columns") or [])


def predict_with_hierarchical_model(
    records,
    candidates_by_artwork,
    model,
    *,
    gazetteer_conn=None,
    nominatim_client=None,
    geocode_top_k=3,
    nli_scorer=None,
    llm=None,
    wikidata_client=None,
):
    """Predict the most specific sufficiently precise geographic level.

    Only the `geocode_top_k` candidates with the best NER score are geocoded,
    jointly so that they disambiguate each other.
    For each artwork, returns `place_status_predicted`, the accepted
    `prediction` (or None) and every scored candidate. A model trained with
    NLI features needs `nli_scorer`; one trained with the LLM features needs
    `llm` (a data/llm_places.LocalLlm), which reads only the artworks that
    have candidates. Its answer is returned as `llm_answer`.
    A model trained with the LLM candidates (`model_uses_llm_candidates`)
    also gets the precise places of that answer confirmed by a gazetteer
    (data/llm_candidates.py, `wikidata_client` used for the confirmation);
    they are flagged `from_llm` in the candidates.
    """
    if geocode_top_k < 1:
        raise ValueError("geocode_top_k must be at least 1.")

    feature_columns = model["feature_columns"]
    if nli_scorer is None and model_uses_nli(model):
        raise ValueError("This model uses NLI features: pass an nli_scorer (data/nli.py).")
    uses_llm = model_uses_llm(model)
    if llm is None and uses_llm:
        raise ValueError("This model uses LLM features: pass an llm (data/llm_places.LocalLlm).")
    uses_llm_candidates = model_uses_llm_candidates(model)
    specificity = {level: index for index, level in enumerate(model["specificity_order"])}
    alternatives_cache = {}
    results = {}

    for record in records:
        artwork = _artwork(record)
        artwork_id = artwork.get("id")
        grouped_candidates = sorted(
            group_candidates_by_place(candidates_by_artwork.get(artwork_id, [])).values(),
            key=lambda occurrences: max(occurrence.get("score_ner", 0.0) for occurrence in occurrences),
            reverse=True,
        )

        geocoded = grouped_candidates[:geocode_top_k]
        locations = _geocode_artwork(geocoded, alternatives_cache, gazetteer_conn, nominatim_client)
        locations += [None] * (len(grouped_candidates) - len(geocoded))
        llm_answer = llm.read_places(artwork)[0] if uses_llm and grouped_candidates else None
        candidates = [(occurrences, location, False) for occurrences, location in zip(grouped_candidates, locations)]
        verified = []
        if uses_llm_candidates and llm_answer:
            verified = [
                (place, _with_hierarchy(location, nominatim_client))
                for place, location in verified_precise_places(llm_answer, nominatim_client, wikidata_client)
            ]
            candidates = merge_llm_candidates(
                list(zip(grouped_candidates, locations)), verified, _artwork_text_fields(artwork)
            )

        scored_candidates = []
        for occurrences, location, from_llm in candidates:
            place_name = occurrences[0]["place"]
            features = _hierarchical_candidate_features(occurrences, location, artwork, nli_scorer)
            if uses_llm:
                features.update(candidate_llm_features(place_name, llm_answer))
            if uses_llm_candidates:
                features[LLM_VERIFIED_COLUMN] = llm_verified_feature(location, verified)
            feature_row =np.asarray([[features[column] for column in feature_columns]], dtype=float)
            candidate_level = _candidate_geographic_level(location)
            level_scores, decisions = _level_decisions(feature_row, candidate_level, model, specificity)
            scored_candidates.append({
                "place": place_name,
                "score_ner_max": max(occurrence.get("score_ner", 0.0) for occurrence in occurrences),
                "geolocation": location,
                "candidate_level": candidate_level,
                "level_scores": level_scores,
                "decision": decisions[0] if decisions else None,
                "champs": sorted({occurrence["field"] for occurrence in occurrences}),
                "from_llm": from_llm,
            })

        accepted = sorted(
            (candidate for candidate in scored_candidates if candidate["decision"]),
            key=lambda candidate: (
                specificity[candidate["decision"]["level"]],
                -candidate["decision"]["model_score"],
                -candidate["score_ner_max"],
            ),
        )
        results[artwork_id] = {
            "place_status_predicted": bool(accepted),
            "prediction": accepted[0] if accepted else None,
            "candidates": scored_candidates,
            "llm_answer": llm_answer,
        }
    return results


# ---------------------------------------------------------------------------
# Legacy evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_binary_predictions(records, heuristic_results, threshold=0.5, review_margin=0.1):
    """Evaluate whether an artwork depicts a place, regardless of place identity.

    An artwork is predicted "depicted" when at least one candidate reaches
    `threshold`. Candidates within `review_margin` below the threshold are
    flagged for review. See `evaluate_place_identity` for the identity check.
    """
    if review_margin < 0:
        raise ValueError("review_margin must be non-negative.")

    true_positives = false_positives = true_negatives = false_negatives = 0
    false_positive_ids = []
    false_negative_ids = []
    flagged_predictions = []
    errors = []

    for record in records:
        artwork_id = _artwork(record).get("id")
        actual = _place_status(record) == "depicted"
        artwork_places = heuristic_results.get(artwork_id, [])
        accepted_places = [
            place for place in artwork_places if place.get("score_heuristique", 0) >= threshold
        ]
        predicted = bool(accepted_places)
        rejected_places = [
            {"place": place.get("place"), "score_heuristique": place.get("score_heuristique", 0)}
            for place in artwork_places
            if threshold - review_margin <= place.get("score_heuristique", 0) < threshold
        ]
        if not predicted and rejected_places:
            flagged_predictions.append({"id": artwork_id, "rejected_places": rejected_places})

        if actual and predicted:
            true_positives += 1
        elif predicted:
            false_positives += 1
            false_positive_ids.append(artwork_id)
        elif actual:
            false_negatives += 1
            false_negative_ids.append(artwork_id)
        else:
            true_negatives += 1

        if actual != predicted:
            errors.append({
                "id": artwork_id,
                "actual": actual,
                "predicted": predicted,
                "place_status": _place_status(record),
                "predicted_places": [
                    {"place": place.get("place"), "score_heuristique": place.get("score_heuristique", 0)}
                    for place in accepted_places
                ],
            })

    total = true_positives + false_positives + true_negatives + false_negatives
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    return {
        "total": total,
        "positive_count": true_positives + false_negatives,
        "negative_count": true_negatives + false_positives,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
        "false_positive_ids": false_positive_ids,
        "false_negative_ids": false_negative_ids,
        "flagged_ids": [item["id"] for item in flagged_predictions],
        "flagged_predictions": flagged_predictions,
        "accuracy": _ratio(true_positives + true_negatives, total),
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "errors": errors,
    }


def evaluate_place_identity(
    records,
    heuristic_results,
    fuzzy_threshold=0.85,
    *,
    gazetteer_conn=None,
    nominatim_client=None,
    coordinate_tolerance_km=5.0,
    city_tolerance_km=30.0,
):
    """
    Evaluate the top-1 candidate by name and, when possible, by distance.

    Distance to the annotated point uses `coordinate_tolerance_km`. The city
    metric compares the candidate with the GeoNames centre of the annotated
    city within `city_tolerance_km`; it approximates, rather than tests,
    membership of an administrative boundary.
    """
    if coordinate_tolerance_km < 0 or city_tolerance_km < 0:
        raise ValueError("Coordinate tolerances must be non-negative.")
    can_geocode = gazetteer_conn is not None or nominatim_client is not None

    total_depicted = 0
    correct_identity = 0
    wrong_identity = []
    no_candidate = []
    coordinate_matches = 0
    coordinate_evaluable = 0
    coordinate_resolved_candidates = 0
    coordinate_errors = []
    city_matches = 0
    city_evaluable = 0
    city_resolved_candidates = 0
    city_errors = []

    for record in records:
        annotations = record.get("annotations", {})
        if annotations.get("place_status") != "depicted":
            continue
        artwork_id = _artwork(record).get("id")
        total_depicted += 1

        places = heuristic_results.get(artwork_id, [])
        if not places:
            no_candidate.append(artwork_id)
        depicted_place = annotations.get("depicted_place") or {}
        real_place = depicted_place.get("name")
        top_candidate = places[0] if places else None
        top_place = top_candidate.get("place") if top_candidate else None

        identity_matches = top_place is not None and fuzzy_match(top_place, real_place, fuzzy_threshold)
        if identity_matches:
            correct_identity += 1

        # Distance to the annotated point.
        actual_coordinates = _valid_coordinates(depicted_place)
        predicted_coordinates = _valid_coordinates(top_candidate)
        if predicted_coordinates is None and top_place and can_geocode:
            resolved_candidate = resolve_location(top_place, gazetteer_conn, nominatim_client=nominatim_client)
            if resolved_candidate:
                predicted_coordinates = _valid_coordinates(resolved_candidate)

        distance_to_actual_km = None
        if actual_coordinates is not None:
            coordinate_evaluable += 1
            if predicted_coordinates is not None:
                coordinate_resolved_candidates += 1
                distance_to_actual_km = haversine_distance_km(*actual_coordinates, *predicted_coordinates)
                if distance_to_actual_km <= coordinate_tolerance_km:
                    coordinate_matches += 1
            if distance_to_actual_km is None or distance_to_actual_km > coordinate_tolerance_km:
                coordinate_errors.append({
                    "id": artwork_id,
                    "predicted": top_place,
                    "actual": real_place,
                    "distance_km": distance_to_actual_km,
                })

        if top_candidate and not identity_matches:
            wrong_identity.append({
                "id": artwork_id,
                "predicted": top_place,
                "actual": real_place,
                "distance_km": distance_to_actual_km,
            })

        # Distance to the centre of the annotated city.
        city_name = depicted_place.get("city")
        if city_name and can_geocode and actual_coordinates is not None:
            city_location = resolve_location(
                city_name,
                gazetteer_conn,
                reference_coordinates=actual_coordinates,
                nominatim_client=nominatim_client,
            )
            if city_location is not None:
                city_evaluable += 1
                city_coordinates = _valid_coordinates(city_location)
                distance = None
                if predicted_coordinates is not None:
                    city_resolved_candidates += 1
                    distance = haversine_distance_km(*city_coordinates, *predicted_coordinates)
                    if distance <= city_tolerance_km:
                        city_matches += 1
                if distance is None or distance > city_tolerance_km:
                    city_errors.append({
                        "id": artwork_id,
                        "predicted": top_place,
                        "city": city_name,
                        "distance_km": distance,
                    })

    def optional_ratio(numerator, denominator):
        """numerator / denominator, or None when nothing could be evaluated."""
        return numerator / denominator if denominator else None

    return {
        "total_depicted": total_depicted,
        "correct_identity": correct_identity,
        "wrong_identity_count": len(wrong_identity),
        "no_candidate_count": len(no_candidate),
        "identity_accuracy": _ratio(correct_identity, total_depicted),
        "wrong_identity": wrong_identity,
        "no_candidate_ids": no_candidate,
        "coordinate_matches": coordinate_matches,
        "coordinate_evaluable": coordinate_evaluable,
        "coordinate_resolved_candidates": coordinate_resolved_candidates,
        "coordinate_candidate_coverage": optional_ratio(coordinate_resolved_candidates, coordinate_evaluable),
        "coordinate_tolerance_km": coordinate_tolerance_km,
        "coordinate_accuracy": optional_ratio(coordinate_matches, coordinate_evaluable),
        "coordinate_accuracy_when_geocoded": optional_ratio(coordinate_matches, coordinate_resolved_candidates),
        "coordinate_errors": coordinate_errors,
        "city_matches": city_matches,
        "city_evaluable": city_evaluable,
        "city_resolved_candidates": city_resolved_candidates,
        "city_candidate_coverage": optional_ratio(city_resolved_candidates, city_evaluable),
        "city_tolerance_km": city_tolerance_km,
        "city_proximity_accuracy": optional_ratio(city_matches, city_evaluable),
        "city_proximity_accuracy_when_geocoded": optional_ratio(city_matches, city_resolved_candidates),
        "city_errors": city_errors,
    }


def compare_heuristic_places_with_annotations(records, heuristic_results, threshold=0.4):
    """Compare heuristic acceptance with singular depicted-place annotations."""
    real_depicted_artworks = []
    heuristic_accepted_artworks = []
    artworks_with_discrepancy = []
    real_depicted_places = 0
    heuristic_accepted_places = 0

    for record in records:
        artwork_id = _artwork(record).get("id")
        annotations = record.get("annotations", {})
        is_real_depicted = (
            annotations.get("place_status") == "depicted"
            and annotations.get("depicted_place") is not None
        )
        accepted_places = [
            place for place in heuristic_results.get(artwork_id, [])
            if place.get("score_heuristique", 0) >= threshold
        ]

        if is_real_depicted:
            real_depicted_artworks.append(artwork_id)
            real_depicted_places += 1
        if accepted_places:
            heuristic_accepted_artworks.append(artwork_id)
            heuristic_accepted_places += len(accepted_places)
        if is_real_depicted != bool(accepted_places):
            artworks_with_discrepancy.append({
                "id": artwork_id,
                "real_depicted": is_real_depicted,
                "accepted": bool(accepted_places),
            })

    return {
        "real_depicted_artworks": len(real_depicted_artworks),
        "heuristic_accepted_artworks": len(heuristic_accepted_artworks),
        "real_depicted_places": real_depicted_places,
        "heuristic_accepted_places": heuristic_accepted_places,
        "artworks_with_discrepancy": artworks_with_discrepancy,
    }
