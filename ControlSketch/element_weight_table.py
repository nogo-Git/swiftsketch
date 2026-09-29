"""Class-level element weight tables generated once per class, then reviewed.

The table replaces the per-image VLM weights: it is produced without an image,
committed under ``configs/element_weights``, and read by the generation side as
fixed data. Nothing here calls a model; ``tools/generate_element_weights.py``
owns the VLM call.
"""

import json
from pathlib import Path

from element_vocab import CONFIG_ROOT, ElementVocabulary

CATEGORIES = ("part", "region", "pattern", "convention", "context")
ZERO_WEIGHT_CATEGORIES = ("convention", "context")
WEIGHT_TOTAL = 100
DEFAULT_WEIGHT_ROOT = CONFIG_ROOT / "element_weights"
SCHEMA_VERSION = 1


def weight_table_path(class_name, root=None):
    root = Path(root) if root is not None else DEFAULT_WEIGHT_ROOT
    return root / f"{class_name}.json"


def build_weight_prompt(class_name, elements):
    """Return the image-free prompt used to draft one class table."""
    elements = list(elements)
    if not elements:
        raise ValueError(f"no commonsense elements for {class_name!r}")
    element_list = ", ".join(elements)
    return f"""The following are the commonsense elements of the category "{class_name}".

  {element_list}

For each element, decide two things.

(a) category — one of:
    "part"       a localized component with its own contour (ear, wheel, handle)
    "region"     a large body region (body, torso, head)
    "pattern"    surface markings (stripes, spots)
    "convention" a drawing convention with no region in a photograph
                 (whiskers, fur lines, motion lines)
    "context"    something present in the photograph but not a part of the
                 object itself (ground, water, held items)

(b) weight — an integer expressing how much this element helps a viewer
    recognize the category in a minimal line drawing. Weights over all
    elements must sum to EXACTLY 100. Give 0 to elements of category
    "convention" or "context".

Return only JSON:
{{"elements":[{{"id":"ears","category":"part","weight":30}}]}}
"""


def largest_remainder(weights, total=WEIGHT_TOTAL):
    """Scale non-negative weights to integers summing to exactly ``total``."""
    weights = [max(float(value), 0.0) for value in weights]
    if total < 0:
        raise ValueError("total must be non-negative")
    if not weights:
        if total:
            raise ValueError("cannot distribute a positive total over no elements")
        return []
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("cannot rebalance weights that are all zero")
    raw = [value * total / weight_sum for value in weights]
    allocation = [int(value) for value in raw]
    remainder = total - sum(allocation)
    if remainder:
        order = sorted(
            range(len(raw)),
            key=lambda index: (-(raw[index] - allocation[index]), index),
        )
        for index in order[:remainder]:
            allocation[index] += 1
    return allocation


def parse_weight_table(text, elements, class_name, vocabulary=None):
    """Map raw VLM JSON onto the canonical element list.

    Returns ``(entries, problems)``. ``entries`` covers every canonical element
    in order; ``problems`` records everything a human reviewer must look at.
    """
    from semantic_part_enumerator import _extract_json

    elements = list(elements)
    vocabulary = vocabulary or ElementVocabulary()
    data = _extract_json(text)
    if isinstance(data, list):
        data = {"elements": data}
    if not isinstance(data, dict):
        raise TypeError("weight-table JSON root must be an object or array")
    items = data.get("elements")
    if not isinstance(items, list):
        raise ValueError("weight-table JSON must contain an 'elements' array")

    problems = []
    raw = {}
    for item in items:
        if not isinstance(item, dict):
            problems.append(f"skipped non-object entry: {item!r}")
            continue
        name = str(item.get("id", "")).strip()
        if not name:
            problems.append(f"skipped entry without an id: {item!r}")
            continue
        matched, _ = vocabulary.match(name, elements, class_name)
        if matched is None:
            problems.append(f"unknown element from the model: {name!r}")
            continue
        if matched in raw:
            problems.append(f"duplicate entry for {matched!r}; kept the first")
            continue
        category = str(item.get("category", "")).strip().lower()
        if category not in CATEGORIES:
            problems.append(
                f"{matched}: unknown category {category!r}; defaulted to 'part'"
            )
            category = "part"
        try:
            weight = float(item.get("weight"))
        except (TypeError, ValueError):
            problems.append(f"{matched}: unusable weight; defaulted to 0")
            weight = 0.0
        if weight < 0:
            problems.append(f"{matched}: negative weight {weight}; clamped to 0")
            weight = 0.0
        raw[matched] = {"category": category, "weight": weight}

    for name in elements:
        if name not in raw:
            problems.append(f"{name}: missing from the model output; weight 0")
            raw[name] = {"category": "part", "weight": 0.0}

    raw_total = sum(entry["weight"] for entry in raw.values())
    if abs(raw_total - WEIGHT_TOTAL) > 1e-6:
        problems.append(f"raw weights summed to {raw_total:g}, not {WEIGHT_TOTAL}")

    adjusted = []
    for name in elements:
        entry = raw[name]
        weight = entry["weight"]
        if entry["category"] in ZERO_WEIGHT_CATEGORIES and weight > 0:
            problems.append(
                f"{name}: category {entry['category']} carried weight "
                f"{weight:g}; zeroed"
            )
            weight = 0.0
        adjusted.append(weight)

    entries = [
        {
            "id": name,
            "category": raw[name]["category"],
            "weight": weight,
            "raw_weight": raw[name]["weight"],
        }
        for name, weight in zip(elements, adjusted)
    ]
    for entry, weight in zip(entries, largest_remainder(adjusted)):
        entry["weight"] = weight
    return entries, problems


def build_table(class_name, entries, model_id, generated_at, prompt=""):
    import hashlib

    return {
        "schema_version": SCHEMA_VERSION,
        "class": class_name,
        "generated_by": model_id,
        "generated_at": generated_at,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "reviewed": False,
        "elements": {
            entry["id"]: {
                "category": entry["category"],
                "weight": int(entry["weight"]),
                "include": entry["category"] not in ZERO_WEIGHT_CATEGORIES,
                "raw_weight": entry["raw_weight"],
            }
            for entry in entries
        },
    }


def load_weight_table(class_name, root=None):
    path = weight_table_path(class_name, root)
    if not path.is_file():
        raise FileNotFoundError(f"no element weight table for {class_name!r}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_table(table, elements=None):
    """Return the list of problems that block using a table as fixed data."""
    problems = []
    entries = table.get("elements")
    if not isinstance(entries, dict) or not entries:
        return ["table has no 'elements' object"]
    if elements is not None:
        elements = list(elements)
        missing = [name for name in elements if name not in entries]
        extra = [name for name in entries if name not in elements]
        if missing:
            problems.append(f"missing elements: {missing}")
        if extra:
            problems.append(f"elements outside the commonsense list: {extra}")
    total = 0
    for name, entry in entries.items():
        category = entry.get("category")
        if category not in CATEGORIES:
            problems.append(f"{name}: unknown category {category!r}")
        weight = entry.get("weight")
        if not isinstance(weight, int) or isinstance(weight, bool) or weight < 0:
            problems.append(f"{name}: weight must be a non-negative integer")
            continue
        if category in ZERO_WEIGHT_CATEGORIES and weight != 0:
            problems.append(f"{name}: category {category} must have weight 0")
        if not isinstance(entry.get("include"), bool):
            problems.append(f"{name}: include must be a boolean")
        total += weight
    if total != WEIGHT_TOTAL:
        problems.append(f"weights sum to {total}, not {WEIGHT_TOTAL}")
    return problems


THIN_CATEGORIES = ("pattern", "convention", "context")
DEFAULT_VERIFICATION_PATH = CONFIG_ROOT / "mask_verification.json"
# Statuses that keep an element out of the segmenter's target set.
# duplicate_of is no longer one of them: the per-image mask IoU rule in
# semantic_pipeline.remove_duplicate_masks decides duplicates instead.
EXCLUDED_STATUSES = ("unreliable",)


def is_thin(name, entry):
    """True when the element reads as lines rather than a region.

    This marks elements a sparse line drawing should not spend strokes on, not
    elements a segmenter cannot find. Visual inspection at threshold 0.3 showed
    SAM3 returning accurate masks for guitar strings and bicycle spokes, so the
    flag is a design decision about what to draw, not a physical limit.
    """
    if "thin" in entry:
        return bool(entry["thin"])
    return entry.get("category") in THIN_CATEGORIES


def thin_weight(table):
    """Share of the class weight that sits on line-like elements, in percent."""
    return sum(
        entry["weight"] for name, entry in table["elements"].items()
        if is_thin(name, entry)
    )


def load_mask_verification(path=None):
    """Verdicts from inspecting the masks SAM3 returns, keyed 'class/element'."""
    path = Path(path) if path else DEFAULT_VERIFICATION_PATH
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("elements", {})


def verification_status(class_name, element_id, verification):
    """Verdict for one element, or None when it was never inspected."""
    row = (verification or {}).get(f"{class_name}/{element_id}")
    return row.get("status") if row else None


def included_elements(table):
    """Element ids the table sends to the segmenter, in table order."""
    return [
        name for name, entry in table["elements"].items()
        if entry.get("include", True)
    ]
