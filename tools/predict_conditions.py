"""Static prediction for the element_source x instance_floor experiment.

Weights come from the committed class tables in every condition; only the
element set changes. That keeps the four cells comparable, so the numbers are a
prediction about the allocation, not about the weights.

The ``all`` element sets are an UPPER BOUND: they assume SAM3 returns a mask for
every element sent to it. The measured runs sit below this, because an element
only reaches the allocator once ``sam3_present`` is true. The ``vlm_raw`` set is
the matching upper bound for the current pipeline; ``vlm_kept`` is what SAM3
actually retained on those runs.

Neither the VLM nor SAM3 is called. The VLM element sets are read from the
cached enumerations of the baseline runs.

Run with conda run -n mysketch_env python tools/predict_conditions.py.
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
    WEIGHT_TOTAL, is_thin, load_weight_table,
)
from measure_budget_pressure import DEFAULT_CLASSES, element_budget  # noqa: E402
from semantic_init import allocate_elements  # noqa: E402

DEFAULT_CACHE = ROOT / "ControlSketch/output_sdxl_commonsense/_semantic_cache"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/condition_prediction.csv"
STROKE_COUNTS = (16, 24, 32)
ELEMENT_SETS = ("vlm_kept", "vlm_raw", "all")
INSTANCE_FLOORS = ("per_element", "none")
CONDITIONS = {
    ("vlm_kept", "per_element"): "D0",
    ("vlm_kept", "none"): "D0a",
    ("all", "per_element"): "D0b",
    ("all", "none"): "D1",
    ("vlm_raw", "per_element"): "D0-upper",
    ("vlm_raw", "none"): "D0a-upper",
}


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--stroke-counts", nargs="+", type=int, default=list(STROKE_COUNTS)
    )
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--weight-threshold", type=float, default=0.05)
    return parser


def load_enumerations(cache_root):
    """Map (class, image) to the element ids the VLM returned and SAM3 kept."""
    enumerations = {}
    unmatched = defaultdict(set)
    for path in sorted(Path(cache_root).glob("**/parts.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = (payload["class"], payload["image_id"])
        if key in enumerations:
            raise ValueError(f"duplicate cached enumeration for {key}")
        matched = {}
        for field, name in (("vlm_parts", "vlm_raw"), ("parts", "vlm_kept")):
            ids = set()
            for item in payload.get(field, []):
                candidate = item.get("matched_candidate")
                if candidate:
                    ids.add(candidate)
                else:
                    unmatched[payload["class"]].add(item["name"])
            matched[name] = ids
        enumerations[key] = matched
    return enumerations, unmatched


def class_elements(class_name):
    table = load_weight_table(class_name)
    return [
        {
            "element": name,
            "weight": entry["weight"],
            "thin": is_thin(name, entry),
        }
        for name, entry in table["elements"].items() if entry["include"]
    ]


def measure_set(all_elements, subset, total_points, beta, instance_floor,
                weight_threshold):
    """Allocate over ``subset`` but score against the whole class."""
    budget = element_budget(total_points, beta)
    chosen = [item for item in all_elements if item["element"] in subset]
    reachable = sum(
        item["weight"] for item in all_elements if not item["thin"]
    )
    if not chosen:
        return {
            "budget": budget, "n_elements": 0, "n_allocated": 0,
            "allocated_weight": 0, "allocated_weight_fraction": 0.0,
            "allocated_of_reachable": 0.0,
            "set_weight_fraction": 0.0, "unallocated_elements": "",
        }
    allocation = allocate_elements(
        [item["weight"] for item in chosen], budget,
        instance_floor=instance_floor, weight_threshold=weight_threshold,
    )
    reached = [item for item, k in zip(chosen, allocation) if int(k) >= 1]
    missed = [item["element"] for item, k in zip(chosen, allocation) if int(k) < 1]
    allocated = sum(item["weight"] for item in reached)
    return {
        "budget": budget,
        "n_elements": len(chosen),
        "n_allocated": len(reached),
        "allocated_weight": allocated,
        "allocated_weight_fraction": allocated / WEIGHT_TOTAL,
        "allocated_of_reachable": (
            sum(item["weight"] for item in reached if not item["thin"])
            / reachable if reachable else 1.0
        ),
        # How much weight the element set carries before allocation touches it.
        "set_weight_fraction": (
            sum(item["weight"] for item in chosen) / WEIGHT_TOTAL
        ),
        "unallocated_elements": "|".join(missed),
    }


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    enumerations, unmatched = load_enumerations(args.cache)
    if not enumerations:
        raise SystemExit(f"no cached enumerations under {args.cache}")

    rows = []
    for class_name in args.classes:
        elements = class_elements(class_name)
        every = {item["element"] for item in elements}
        images = sorted(
            image for klass, image in enumerations if klass == class_name
        )
        if not images:
            raise SystemExit(f"no cached enumeration for class {class_name}")
        for image_id in images:
            sets = dict(enumerations[(class_name, image_id)])
            sets["all"] = every
            for element_set in ELEMENT_SETS:
                subset = sets[element_set] & every
                for instance_floor in INSTANCE_FLOORS:
                    for total_points in args.stroke_counts:
                        result = measure_set(
                            elements, subset, total_points, args.beta,
                            instance_floor, args.weight_threshold,
                        )
                        rows.append({
                            "condition": CONDITIONS[
                                (element_set, instance_floor)
                            ],
                            "class_name": class_name,
                            "image_id": image_id,
                            "element_set": element_set,
                            "is_upper_bound": element_set != "vlm_kept",
                            "instance_floor": instance_floor,
                            "n": total_points,
                            "beta": args.beta,
                            "n_elements_included": len(elements),
                            **result,
                        })
    write_csv(args.output, rows)
    print(f"wrote {args.output}")

    order = ["D0", "D0a", "D0b", "D1", "D0-upper", "D0a-upper"]
    for metric in ("allocated_weight_fraction", "allocated_of_reachable"):
        print(f"\n{metric}, beta = {args.beta}")
        header = f"{'cond':10s} {'n':>3s} " + " ".join(
            f"{name[:8]:>8s}" for name in args.classes
        ) + f" {'mean':>6s}"
        print(header)
        for condition in order:
            for total_points in args.stroke_counts:
                per_class = {}
                for class_name in args.classes:
                    subset = [
                        row[metric] for row in rows
                        if row["condition"] == condition
                        and row["class_name"] == class_name
                        and row["n"] == total_points
                    ]
                    per_class[class_name] = sum(subset) / len(subset)
                mean = sum(per_class.values()) / len(per_class)
                cells = " ".join(
                    f"{per_class[name]:8.3f}" for name in args.classes
                )
                print(f"{condition:10s} {total_points:3d} {cells} {mean:6.3f}")
            print()

    print("weight carried by the element set before allocation (set_weight_fraction)")
    for element_set in ELEMENT_SETS:
        per_class = {}
        for class_name in args.classes:
            subset = [
                row["set_weight_fraction"] for row in rows
                if row["element_set"] == element_set
                and row["class_name"] == class_name
                and row["n"] == args.stroke_counts[0]
                and row["instance_floor"] == "none"
            ]
            per_class[class_name] = sum(subset) / len(subset)
        cells = " ".join(f"{per_class[name]:8.3f}" for name in args.classes)
        mean = sum(per_class.values()) / len(per_class)
        print(f"{element_set:10s}     {cells} {mean:6.3f}")

    if unmatched:
        print("\nVLM names with no CommonSketch element (dropped from the sets)")
        for class_name, names in sorted(unmatched.items()):
            print(f"  {class_name}: {', '.join(sorted(names))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
