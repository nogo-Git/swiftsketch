"""Decide which elements reach the segmenter, and under what noun phrase.

The VLM no longer gates this set. ``element_source`` picks the set, SAM3's
presence token decides what actually exists in the image, and the class weight
table supplies the weights when ``weight_source`` asks for them.
"""

import json
from pathlib import Path

from element_vocab import CONFIG_ROOT, ElementVocabulary
from element_weight_table import (
    EXCLUDED_STATUSES,
    is_thin,
    load_mask_verification,
    load_weight_table,
    verification_status,
)

ELEMENT_SOURCES = ("vlm_filtered", "all", "commonsense")
WEIGHT_SOURCES = ("vlm", "table")
DEFAULT_NOUN_PHRASE_RULES = CONFIG_ROOT / "noun_phrase_rules.json"


def load_noun_phrase_rules(path=None):
    path = Path(path) if path else DEFAULT_NOUN_PHRASE_RULES
    return json.loads(path.read_text(encoding="utf-8"))


def noun_phrase(element_id, class_name, rules, prepend_class=None):
    """Turn an element identifier into a short noun phrase for the segmenter."""
    overrides = rules.get("overrides", {}).get(class_name, {})
    phrase = overrides.get(element_id, str(element_id).replace("_", " "))
    phrase = " ".join(phrase.lower().split())
    if prepend_class is None:
        prepend_class = bool(rules.get("prepend_class", True))
    blocked = set(rules.get("no_class_prefix", {}).get(class_name, ()))
    label = rules.get("class_phrase", {}).get(
        class_name, str(class_name).replace("_", " ")
    ).lower()
    if prepend_class and element_id not in blocked and label not in phrase.split():
        phrase = f"{label} {phrase}"
    max_words = int(rules.get("max_words", 4))
    words = phrase.split()
    if len(words) > max_words:
        # Keep the class label and the tail of the phrase, which carries the part.
        head = words[:1] if prepend_class and words[0] == label else []
        phrase = " ".join(head + words[len(words) - (max_words - len(head)):])
    return phrase


def _qwen_names(components):
    for component in components or ():
        name = getattr(component, "name", None)
        if name is None and isinstance(component, dict):
            name = component.get("name")
        if name:
            yield name


def resolve_targets(
    class_name,
    element_source,
    qwen_components=None,
    table=None,
    rules=None,
    vocabulary=None,
    weight_root=None,
    prepend_class=None,
    verification=None,
):
    """Return the ordered element records to send to the segmenter.

    ``vlm_filtered`` keeps the current behaviour: only what the VLM listed.
    ``commonsense`` takes the included elements of the class table.
    ``all`` takes those plus any image-specific part the VLM named that the
    table does not already cover. The VLM is never used to remove an element.

    ``verification`` drops elements whose masks were inspected and found not to
    be the named part. Pass ``{}`` to send every element regardless.
    """
    if element_source not in ELEMENT_SOURCES:
        raise ValueError(f"unknown element_source: {element_source}")
    vocabulary = vocabulary or ElementVocabulary()
    rules = rules if rules is not None else load_noun_phrase_rules()
    verification = (
        load_mask_verification() if verification is None else verification
    )
    if element_source != "vlm_filtered" and table is None:
        table = load_weight_table(class_name, weight_root)

    targets = []
    seen = {}

    excluded = []

    def add(element_id, source, entry=None):
        status = verification_status(class_name, element_id, verification)
        if status in EXCLUDED_STATUSES:
            excluded.append((element_id, status))
            return
        key = vocabulary.normalize(element_id, class_name)[0]
        if key in seen:
            seen[key]["source"] = (
                "both" if seen[key]["source"] != source else source
            )
            return
        record = {
            "element_id": element_id,
            "noun_phrase": noun_phrase(
                element_id, class_name, rules, prepend_class
            ),
            "source": source,
            "category": entry["category"] if entry else None,
            "weight": entry["weight"] if entry else 0,
            "thin": is_thin(element_id, entry) if entry else False,
        }
        seen[key] = record
        targets.append(record)

    if element_source == "vlm_filtered":
        entries = (table or {}).get("elements", {}) if table else {}
        for name in _qwen_names(qwen_components):
            matched, _ = vocabulary.match(name, list(entries), class_name)
            add(matched or name, "qwen", entries.get(matched) if matched else None)
        return targets

    entries = table["elements"]
    for element_id, entry in entries.items():
        if entry.get("include", True):
            add(element_id, "commonsense", entry)

    if element_source == "all":
        for name in _qwen_names(qwen_components):
            matched, _ = vocabulary.match(name, list(entries), class_name)
            if matched is not None:
                if entries[matched].get("include", True):
                    add(matched, "qwen", entries[matched])
                # An excluded element stays excluded: the table is the authority
                # on conventions and context, not the per-image enumeration.
                continue
            add(name, "qwen", None)
    return targets


def resolve_weights(targets, weight_source, qwen_weights=None):
    """Weight per retained element, normalised to sum to one.

    ``vlm`` reproduces the current pipeline. ``table`` uses the reviewed class
    weights, which are the same for every image of a class.
    """
    if weight_source not in WEIGHT_SOURCES:
        raise ValueError(f"unknown weight_source: {weight_source}")
    if weight_source == "vlm":
        qwen_weights = qwen_weights or {}
        raw = [
            float(qwen_weights.get(target["element_id"], 0.0))
            for target in targets
        ]
    else:
        raw = [float(target["weight"]) for target in targets]
    total = sum(value for value in raw if value > 0)
    if total <= 0:
        raw = [1.0] * len(targets)
        total = float(len(targets)) or 1.0
    return {
        target["element_id"]: max(value, 0.0) / total
        for target, value in zip(targets, raw)
    }
