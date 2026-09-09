"""Measure how tight the element stroke budget is before anything is generated.

Static: reads the committed weight tables and the instance-count estimates.
Neither the VLM nor SAM3 is called, and no image is touched.

Run with conda run -n mysketch_env python tools/measure_budget_pressure.py.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_analysis_common import write_csv  # noqa: E402
from element_weight_table import (  # noqa: E402
    DEFAULT_WEIGHT_ROOT,
    load_weight_table,
)
from semantic_init import outline_split  # noqa: E402

DEFAULT_CLASSES = (
    "airplane", "bicycle", "elephant", "fish", "flower",
    "guitar", "horse", "house", "rabbit", "teapot",
)
DEFAULT_INSTANCES = ROOT / "configs/element_instances.json"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/budget_pressure.csv"
STROKE_COUNTS = (16, 24, 32)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--weight-root", default=str(DEFAULT_WEIGHT_ROOT))
    parser.add_argument("--instances", default=str(DEFAULT_INSTANCES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--outline-budget-ratio", type=float, default=0.5,
        help="beta: the share of the stroke budget reserved for the outline",
    )
    parser.add_argument(
        "--max-masks-per-part", type=int, default=4,
        help="cap SAM3 applies per noun phrase; bounds the achievable n_instances",
    )
    parser.add_argument(
        "--stroke-counts", nargs="+", type=int, default=list(STROKE_COUNTS)
    )
    return parser


def element_budget(total_points, beta):
    """Strokes left for the elements once the outline takes its share."""
    return outline_split(total_points, beta)[1]


def drop_for_budget(elements, budget):
    """Task 3's rule: shed the lowest-weight elements until the floors fit."""
    kept = list(elements)
    dropped = []
    while kept and sum(item["instances"] for item in kept) > budget:
        victim = min(kept, key=lambda item: (item["weight"], item["element"]))
        kept.remove(victim)
        dropped.append(victim["element"])
    return kept, dropped


def class_rows(class_name, weight_root, instance_counts, args):
    table = load_weight_table(class_name, weight_root)
    counts = instance_counts[class_name]
    missing = [name for name in table["elements"] if name not in counts]
    if missing:
        raise KeyError(f"no instance estimate for {class_name}: {missing}")
    included = [
        {
            "element": name,
            "weight": entry["weight"],
            "instances": counts[name],
            "instances_capped": min(counts[name], args.max_masks_per_part),
        }
        for name, entry in table["elements"].items() if entry["include"]
    ]
    row = {
        "class_name": class_name,
        "n_elements_total": len(table["elements"]),
        "n_elements_included": len(included),
        "sum_instances": sum(item["instances"] for item in included),
        "sum_instances_capped": sum(item["instances_capped"] for item in included),
    }
    for total_points in args.stroke_counts:
        budget = element_budget(total_points, args.outline_budget_ratio)
        row[f"budget_{total_points}"] = budget
        row[f"deficit_{total_points}"] = row["sum_instances"] - budget
        row[f"deficit_capped_{total_points}"] = (
            row["sum_instances_capped"] - budget
        )
        # One stroke per element, ignoring instances: the weakest requirement.
        row[f"deficit_elements_{total_points}"] = (
            row["n_elements_included"] - budget
        )
    smallest = min(args.stroke_counts)
    budget = element_budget(smallest, args.outline_budget_ratio)
    _, dropped = drop_for_budget(included, budget)
    _, dropped_capped = drop_for_budget(
        [dict(item, instances=item["instances_capped"]) for item in included],
        budget,
    )
    row[f"dropped_at_{smallest}"] = "|".join(dropped)
    row[f"n_dropped_at_{smallest}"] = len(dropped)
    row[f"dropped_capped_at_{smallest}"] = "|".join(dropped_capped)
    row[f"n_dropped_capped_at_{smallest}"] = len(dropped_capped)
    row["dropped_weight_sum"] = sum(
        item["weight"] for item in included if item["element"] in set(dropped)
    )
    return row, included


def largest_feasible_beta(rows_by_class, stroke_counts, key="sum_instances"):
    """Exact largest outline share that still leaves room for every floor.

    Returns ``{n: (beta, binding_class, needed)}`` with ``beta`` None when even
    the whole budget is too small.
    """
    binding = max(rows_by_class, key=lambda row: row[key])
    needed = binding[key]
    results = {}
    for total_points in stroke_counts:
        beta = (
            (total_points - needed) / total_points
            if needed <= total_points else None
        )
        results[total_points] = (beta, binding["class_name"], needed)
    return results


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    instance_counts = json.loads(Path(args.instances).read_text(encoding="utf-8"))
    rows = []
    details = {}
    for class_name in args.classes:
        row, included = class_rows(
            class_name, args.weight_root, instance_counts, args
        )
        rows.append(row)
        details[class_name] = included

    write_csv(args.output, rows)
    print(f"wrote {args.output}")

    beta = args.outline_budget_ratio
    print(f"\nbeta = {beta} (outline share), instance counts are estimates")
    header = (
        f"{'class':10s} {'inc':>3s} {'sumI':>4s} {'cap':>4s} "
        + " ".join(f"{'b' + str(n):>5s} {'d' + str(n):>4s}" for n in args.stroke_counts)
    )
    print(header)
    for row in rows:
        cells = " ".join(
            f"{row['budget_' + str(n)]:5d} {row['deficit_' + str(n)]:4d}"
            for n in args.stroke_counts
        )
        print(
            f"{row['class_name']:10s} {row['n_elements_included']:3d} "
            f"{row['sum_instances']:4d} {row['sum_instances_capped']:4d} {cells}"
        )

    for total_points in args.stroke_counts:
        over = [
            row["class_name"] for row in rows
            if row[f"deficit_{total_points}"] > 0
        ]
        over_capped = [
            row["class_name"] for row in rows
            if row[f"deficit_capped_{total_points}"] > 0
        ]
        print(
            f"\nn={total_points}: deficit > 0 in {len(over)}/{len(rows)} classes "
            f"({', '.join(over) or 'none'})"
        )
        print(
            f"          with the SAM3 cap of {args.max_masks_per_part}: "
            f"{len(over_capped)}/{len(rows)} ({', '.join(over_capped) or 'none'})"
        )

    smallest = min(args.stroke_counts)
    print(f"\ndropped at n={smallest}, beta={beta}:")
    for row in rows:
        print(
            f"  {row['class_name']:10s} "
            f"{row[f'n_dropped_at_{smallest}']:2d} dropped "
            f"(weight {row['dropped_weight_sum']:3d}): "
            f"{row[f'dropped_at_{smallest}'].replace('|', ', ') or '-'}"
        )

    print("\nlargest beta with no deficit in any class (exact):")
    for key, label in (
        ("sum_instances", "estimated"),
        ("sum_instances_capped", f"capped@{args.max_masks_per_part}"),
        ("n_elements_included", "1 per elem"),
    ):
        feasible = largest_feasible_beta(rows, args.stroke_counts, key=key)
        for total_points, (beta, binding, needed) in feasible.items():
            print(
                f"  {label:12s} n={total_points:2d}: "
                + (
                    f"beta <= {beta:.4f}"
                    if beta is not None
                    else "impossible, even beta = 0"
                )
                + f"   (binding: {binding} needs {needed})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
