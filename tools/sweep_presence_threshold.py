"""Replay SAM3 presence at several thresholds from one stored measurement.

Presence at threshold t follows from the per-detection table: keep detections
scoring above t, take the first ``max_masks_per_part`` in the model's own query
order, and ask whether any clears both area filters. No SAM3 call is made, so
every threshold at or above the recorded one is exact.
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
from element_weight_table import WEIGHT_TOTAL  # noqa: E402
from predict_conditions import class_elements, measure_set  # noqa: E402

DEFAULT_INPUT = ROOT / "outputs/analysis/element_recovery"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/presence_threshold_sweep.csv"
THRESHOLDS = (0.5, 0.4, 0.3, 0.25, 0.2)
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower",
           "guitar", "horse", "house", "rabbit", "teapot")


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=list(THRESHOLDS))
    parser.add_argument("--max-masks-per-part", type=int, default=4)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--instance-floor", default="none")
    return parser


def presence_at(detections, threshold, max_masks_per_part):
    """Rebuild (present, n_instances) exactly as the segmenter would."""
    above = [row for row in detections if (row["score"] or 0.0) > threshold]
    above.sort(key=lambda row: row["index"])
    selected = above[:max_masks_per_part]
    passing = [
        row for row in selected
        if row["passes_min_area"] and row["passes_max_area_ratio"]
    ]
    return bool(passing), len(passing)


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(args.input).glob("*.json"))
    ]
    if not results:
        raise SystemExit(f"no measurements under {args.input}")
    recorded = min(result["confidence_threshold"] for result in results)
    too_low = [t for t in args.thresholds if t < recorded]
    if too_low:
        raise SystemExit(
            f"thresholds {too_low} sit below the recorded {recorded}; "
            "re-run the measurement with a lower --confidence-threshold"
        )

    rows = []
    per_element = defaultdict(dict)
    for threshold in args.thresholds:
        for result in results:
            present_ids = set()
            for element in result["elements"]:
                present, instances = presence_at(
                    element["detections"], threshold, args.max_masks_per_part
                )
                if present:
                    present_ids.add(element["element_id"])
                per_element[
                    (result["class"], element["element_id"])
                ].setdefault(threshold, []).append(present)
                rows.append({
                    "threshold": threshold,
                    "class_name": result["class"],
                    "image_id": result["image_id"],
                    "element_id": element["element_id"],
                    "weight": element["weight"],
                    "thin": element["thin"],
                    "sam3_score": element["sam3_score"],
                    "present": present,
                    "n_instances": instances,
                })
    write_csv(args.output, rows)
    print(f"wrote {args.output}  ({len(rows)} rows)")

    print(f"\npresent elements per image, and allocated_weight_fraction "
          f"(n={args.n}, beta={args.beta}, floor={args.instance_floor})")
    header = f"{'thr':>5s} " + " ".join(f"{c[:8]:>8s}" for c in CLASSES)
    print(header + f" {'mean':>6s} {'awf':>6s} {'presW':>6s}")
    for threshold in args.thresholds:
        counts, fractions, present_weight = defaultdict(list), [], []
        for result in results:
            present = {
                row["element_id"] for row in rows
                if row["threshold"] == threshold
                and row["image_id"] == result["image_id"]
                and row["class_name"] == result["class"] and row["present"]
            }
            counts[result["class"]].append(len(present))
            present_weight.append(sum(
                element["weight"] for element in result["elements"]
                if element["element_id"] in present
            ))
            fractions.append(measure_set(
                class_elements(result["class"]), present, args.n, args.beta,
                args.instance_floor, 0.05,
            )["allocated_weight_fraction"])
        cells = " ".join(
            f"{sum(counts[c]) / len(counts[c]):8.1f}" if counts[c] else f"{'-':>8s}"
            for c in CLASSES
        )
        mean_count = sum(sum(v) for v in counts.values()) / len(results)
        print(f"{threshold:5.2f} {cells} {mean_count:6.1f} "
              f"{sum(fractions) / len(fractions):6.3f} "
              f"{sum(present_weight) / len(present_weight):6.1f}")

    order = sorted(args.thresholds, reverse=True)
    print("\nelements that turn present as the threshold drops")
    for previous, threshold in zip(order, order[1:]):
        gained = []
        for (class_name, element_id), by_threshold in sorted(per_element.items()):
            before = sum(by_threshold[previous])
            after = sum(by_threshold[threshold])
            if after > before:
                gained.append(
                    f"{class_name}/{element_id} {before}->{after}/5"
                )
        print(f"  {previous} -> {threshold}: "
              + (", ".join(gained) if gained else "nothing"))

    print("\nper-element present rate by threshold (only elements that change)")
    print(f"{'class/element':30s} {'w':>3s} " +
          " ".join(f"{t:>5.2f}" for t in order))
    for (class_name, element_id), by_threshold in sorted(per_element.items()):
        rates = [sum(by_threshold[t]) for t in order]
        if len(set(rates)) == 1:
            continue
        weight = next(
            row["weight"] for row in rows
            if row["class_name"] == class_name
            and row["element_id"] == element_id
        )
        print(f"{class_name + '/' + element_id:30s} {weight:3d} " +
              " ".join(f"{value:5d}" for value in rates))
    return 0


if __name__ == "__main__":
    sys.exit(main())
