"""How much of the Coverage denominator the generator can never draw.

Coverage is |{visible and represented}| / |{visible}|, where visible means the
evaluator judged the element present in the reference photograph. The generator
does not send every element to the segmenter: category context and convention
are excluded by policy, and a further set was excluded after inspecting the
masks SAM3 returns. Any of those that the evaluator judges visible sits in the
denominator with no way of ever entering the numerator.

    ceiling = 1 - (excluded elements in the denominator) / (denominator)

Read only: the evaluator's detail JSON files are parsed, nothing is re-run.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

from element_analysis_common import write_csv  # noqa: E402
from element_weight_table import (  # noqa: E402
    is_thin, load_mask_verification, load_weight_table,
)

DEFAULT_DETAILS = ROOT / "outputs/analysis/stage3_eval/D0b_details"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/coverage_ceiling.csv"
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower",
           "guitar", "horse", "house", "rabbit", "teapot")


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", default=str(DEFAULT_DETAILS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--visibility-threshold", type=float, default=0.0,
        help="an element counts as visible when its score exceeds this",
    )
    return parser


def classify(class_name):
    """Why each element of a class is or is not sent to the segmenter."""
    table = load_weight_table(class_name)["elements"]
    verification = load_mask_verification()
    kinds = {}
    for name, entry in table.items():
        key = f"{class_name}/{name}"
        status = verification.get(key, {}).get("status")
        if not entry.get("include", True):
            kinds[name] = f"excluded_{entry['category']}"
        elif status in ("unreliable", "duplicate_of"):
            kinds[name] = f"excluded_{status}"
        elif is_thin(name, entry):
            kinds[name] = "sent_thin"
        else:
            kinds[name] = "sent"
    return kinds


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    kinds = {c: classify(c) for c in CLASSES}
    excluded = {"excluded_context", "excluded_convention",
                "excluded_unreliable", "excluded_duplicate_of"}

    rows = []
    per_element = defaultdict(lambda: [0, 0])   # visible count, represented
    for path in sorted(Path(args.details).glob("**/*.json")):
        detail = json.loads(path.read_text(encoding="utf-8"))
        class_name = detail["class_name"]
        visible = {
            name for name, score in detail["reference_visibility"].items()
            if float(score) > args.visibility_threshold
        }
        represented = {
            name for name, score in detail["sketch_representation"].items()
            if float(score) > 0
        }
        if not visible:
            continue
        sample = Path(detail["reference_image"]).parents[1].name
        counts = defaultdict(int)
        for name in visible:
            kind = kinds[class_name].get(name, "not_in_table")
            counts[kind] += 1
            key = f"{class_name}/{name}"
            per_element[key][0] += 1
            per_element[key][1] += name in represented
        n_excluded = sum(counts[k] for k in excluded)
        rows.append({
            "class_name": class_name, "sample_id": sample,
            "n_visible": len(visible),
            "n_excluded_in_denominator": n_excluded,
            "n_excluded_context_convention": (
                counts["excluded_context"] + counts["excluded_convention"]),
            "n_excluded_verification": (
                counts["excluded_unreliable"] + counts["excluded_duplicate_of"]),
            "n_sent_thin": counts["sent_thin"],
            "n_sent": counts["sent"],
            "n_not_in_table": counts["not_in_table"],
            "excluded_share": n_excluded / len(visible),
            "ceiling": 1 - n_excluded / len(visible),
            "coverage": len(visible & represented) / len(visible),
        })
    write_csv(args.output, rows)
    print(f"wrote {args.output}  ({len(rows)} images)")

    def mean(key, cls=None):
        subset = [r for r in rows if cls is None or r["class_name"] == cls]
        return sum(r[key] for r in subset) / len(subset)

    print(f"\ndenominator composition (visibility > {args.visibility_threshold})")
    print(f"{'class':10s} {'imgs':>4s} {'|denom|':>7s} {'ctx/conv':>8s} "
          f"{'verif':>6s} {'thin':>5s} {'sent':>5s} {'ceiling':>8s} "
          f"{'coverage':>9s} {'of ceiling':>10s}")
    for cls in list(CLASSES) + [None]:
        subset = [r for r in rows if cls is None or r["class_name"] == cls]
        if not subset:
            continue
        ceiling, coverage = mean("ceiling", cls), mean("coverage", cls)
        print(f"{(cls or 'ALL'):10s} {len(subset):4d} {mean('n_visible', cls):7.2f} "
              f"{mean('n_excluded_context_convention', cls):8.2f} "
              f"{mean('n_excluded_verification', cls):6.2f} "
              f"{mean('n_sent_thin', cls):5.2f} {mean('n_sent', cls):5.2f} "
              f"{ceiling:8.3f} {coverage:9.3f} "
              f"{coverage / ceiling if ceiling else float('nan'):10.3f}")

    print("\nexcluded elements, per element")
    print(f"{'element':34s} {'why':22s} {'visible in':>10s} {'share of denom':>15s}")
    n_images = len(rows)
    for cls in CLASSES:
        for name, kind in kinds[cls].items():
            if kind not in excluded:
                continue
            seen, drawn = per_element[f"{cls}/{name}"]
            if seen == 0:
                continue
            denom = sum(r["n_visible"] for r in rows if r["class_name"] == cls)
            print(f"{cls + '/' + name:34s} {kind:22s} {seen:>6d}/5 img "
                  f"{seen / denom:15.3f}")

    print("\nthin elements that are sent but rarely drawn (reference only)")
    for cls in CLASSES:
        for name, kind in kinds[cls].items():
            if kind != "sent_thin":
                continue
            seen, drawn = per_element[f"{cls}/{name}"]
            if seen:
                print(f"  {cls + '/' + name:30s} visible {seen}/5  "
                      f"represented {drawn}/{seen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
