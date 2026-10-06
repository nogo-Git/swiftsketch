"""Element weight tables that take the VLM weights as they came, with no review.

For the "unreviewed weights" ablation. From a directory of raw VLM outputs
(``<class>.txt``, as tools/generate_element_weights.py writes them to _raw/),
each class table is built mechanically:

  * every element keeps the category, include and thin of the reviewed table in
    configs/element_weights, so only the weight values differ;
  * an element the VLM did not list gets weight 0 (nothing is filled in by hand);
  * excluded elements (include false) get 0, and the included raw weights are
    scaled to sum to 100 by largest remainder, keeping their ratios.

The reviewed tables are only read. Usage:
  python tools/build_vlm_raw_tables.py RAW_DIR OUTPUT_DIR
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_vocab import ElementVocabulary  # noqa: E402
from element_weight_table import (  # noqa: E402
    DEFAULT_WEIGHT_ROOT, WEIGHT_TOTAL, largest_remainder, load_weight_table,
)
from semantic_part_enumerator import _extract_json  # noqa: E402

CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower",
           "guitar", "horse", "house", "rabbit", "teapot")


def raw_weights(text, elements, class_name):
    """{element: raw weight} over the reviewed element list; missing -> 0."""
    data = _extract_json(text)
    items = data.get("elements", []) if isinstance(data, dict) else data
    vocabulary = ElementVocabulary()
    out, unknown = {}, []
    for item in items:
        matched, _ = vocabulary.match(str(item.get("id", "")).strip(), elements, class_name)
        if matched is None:
            unknown.append(item.get("id"))
        elif matched not in out:
            out[matched] = max(float(item.get("weight") or 0.0), 0.0)
    missing = [name for name in elements if name not in out]
    return {name: out.get(name, 0.0) for name in elements}, missing, unknown


def build(class_name, raw_dir):
    reviewed = load_weight_table(class_name, DEFAULT_WEIGHT_ROOT)
    elements = list(reviewed["elements"])
    raw, missing, unknown = raw_weights(
        (Path(raw_dir) / f"{class_name}.txt").read_text(encoding="utf-8"), elements, class_name)
    included = [name for name in elements if reviewed["elements"][name]["include"]]
    scaled = dict(zip(included, largest_remainder([raw[name] for name in included])))
    table = {
        "schema_version": reviewed["schema_version"],
        "class": class_name,
        "generated_by": reviewed["generated_by"],
        "source": f"unreviewed VLM weights from {Path(raw_dir).resolve()}",
        "reviewed": False,
        "elements": {
            name: {**{k: reviewed["elements"][name][k] for k in ("category", "include", "thin")},
                   "weight": int(scaled.get(name, 0)), "raw_weight": raw[name]}
            for name in elements
        },
        "missing_from_vlm": missing,
        "unknown_from_vlm": unknown,
    }
    assert sum(e["weight"] for e in table["elements"].values() if e["include"]) == WEIGHT_TOTAL
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if out.resolve() == DEFAULT_WEIGHT_ROOT.resolve():
        raise SystemExit("refusing to write over the reviewed tables")
    out.mkdir(parents=True, exist_ok=True)
    for class_name in CLASSES:
        table = build(class_name, args.raw_dir)
        (out / f"{class_name}.json").write_text(
            json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{class_name}: missing {table['missing_from_vlm']} unknown {table['unknown_from_vlm']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
