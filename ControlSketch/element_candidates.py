"""Load and match CommonSketch candidates without changing downstream parts."""

import json
import re
from pathlib import Path

from element_vocab import ElementVocabulary


DEFAULT_COMMONSKETCH_ELEMENTS = (
    Path.home()
    / "sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
)
DEFAULT_REFERENCE_VISIBILITY_ROOT = (
    Path.home() / "sketch/eval/outputs_eval_20260825"
)


def normalize_class_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("class name must be a non-empty string")
    value = value.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(value.split())


def load_commonsense_elements(path, class_name):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"CommonSketch elements not found: {path}")
    database = json.loads(path.read_text(encoding="utf-8"))
    target = normalize_class_name(class_name)
    matches = [
        value for key, value in database.items()
        if normalize_class_name(key) == target
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Expected one CommonSketch class for {class_name!r}; "
            f"found {len(matches)}"
        )
    definitions = matches[0].get("elements", [])
    names = [item.get("name") for item in definitions]
    if not names or any(not isinstance(name, str) for name in names):
        raise ValueError(f"Invalid CommonSketch elements for {class_name!r}")
    return names


def _detail_image_id(detail, detail_path=None):
    class_name = normalize_class_name(detail.get("class_name", ""))
    class_token = class_name.replace(" ", "_") + "_"
    pattern = re.compile(rf"^{re.escape(class_token)}(\d+)(?:_|$)")
    sources = [
        detail.get("reference_image", ""),
        detail.get("sketch_image", ""),
        detail_path or "",
    ]
    for source in sources:
        for part in reversed(Path(source).parts):
            match = pattern.match(Path(part).stem)
            if match:
                return class_token + match.group(1)
    return None


def load_reference_visibility(root, class_name, image_id):
    root = Path(root).expanduser()
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No reference visibility JSON under: {root}")
    target_class = normalize_class_name(class_name)
    found = []
    for path in paths:
        try:
            detail = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(detail, dict) or "reference_visibility" not in detail:
            continue
        if normalize_class_name(detail.get("class_name", "")) != target_class:
            continue
        if _detail_image_id(detail, path) == image_id:
            found.append(detail["reference_visibility"])
    if not found:
        raise KeyError(
            f"No reference_visibility for {class_name}/{image_id} in {root}"
        )
    first = found[0]
    if any(item != first for item in found[1:]):
        raise ValueError(
            f"Conflicting reference_visibility for {class_name}/{image_id}"
        )
    return first


def resolve_candidate_parts(
    element_candidates,
    candidate_filter,
    class_name,
    image_path,
    commonsketch_elements_path=DEFAULT_COMMONSKETCH_ELEMENTS,
    reference_visibility_root=DEFAULT_REFERENCE_VISIBILITY_ROOT,
):
    commonsketch_elements_path = (
        commonsketch_elements_path or DEFAULT_COMMONSKETCH_ELEMENTS
    )
    reference_visibility_root = (
        reference_visibility_root or DEFAULT_REFERENCE_VISIBILITY_ROOT
    )
    if element_candidates == "none":
        return None
    if element_candidates != "commonsketch":
        raise ValueError(f"Unknown element_candidates: {element_candidates}")
    if candidate_filter not in {"visible", "all"}:
        raise ValueError(f"Unknown candidate_filter: {candidate_filter}")
    candidates = load_commonsense_elements(
        commonsketch_elements_path, class_name
    )
    if candidate_filter == "all":
        return candidates
    image_id = Path(image_path).stem
    visibility = load_reference_visibility(
        reference_visibility_root, class_name, image_id
    )
    missing = [name for name in candidates if name not in visibility]
    if missing:
        raise ValueError(
            f"Missing visibility values for {class_name}/{image_id}: {missing}"
        )
    return [name for name in candidates if bool(visibility[name])]


def annotate_parts(parts, candidates, class_name, vocabulary=None):
    offered = list(candidates or [])
    vocabulary = vocabulary or ElementVocabulary()
    annotated = []
    for part in parts:
        item = dict(part)
        matched, _ = vocabulary.match(item["name"], offered, class_name)
        item["from_candidate"] = matched is not None
        item["matched_candidate"] = matched
        annotated.append(item)
    return annotated
