"""How much of each class's weight mass the stroke budget can actually reach.

For every (class, n, beta, instance_floor) the element budget is allocated and
we record

    allocated_weight_fraction = sum{ weight_k : n_k >= 1 } / 100

Static: reads the committed weight tables and the instance-count estimates.
Neither the VLM nor SAM3 is called, and no image is touched.

``reachable_weight_fraction`` is the share of the weight left once ``thin``
elements are set aside. thin marks lines rather than regions -- strings,
spokes, surface markings. Visual inspection at threshold 0.3 showed SAM3
returning accurate masks for several of them, so this ceiling is a design
decision about what a sparse drawing should spend strokes on, not a physical
limit on what can be segmented. Read the gap as a policy, not as an allocation
failure.

Run with conda run -n mysketch_env python tools/measure_budget_pressure.py.
"""

import argparse
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_analysis_common import write_csv  # noqa: E402
from element_weight_table import (  # noqa: E402
    DEFAULT_WEIGHT_ROOT,
    WEIGHT_TOTAL,
    is_thin,
    load_weight_table,
)
from semantic_init import (  # noqa: E402
    DEFAULT_WEIGHT_THRESHOLD,
    INSTANCE_FLOOR_MODES,
    allocate_elements,
    outline_split,
)

DEFAULT_CLASSES = (
    "airplane", "bicycle", "elephant", "fish", "flower",
    "guitar", "horse", "house", "rabbit", "teapot",
)
DEFAULT_INSTANCES = ROOT / "configs/element_instances.json"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/budget_pressure.csv"
STROKE_COUNTS = (16, 24, 32)
BETAS = (0.5, 0.35, 0.2)
WEIGHT_THRESHOLDS = (DEFAULT_WEIGHT_THRESHOLD, 0.0)
THIN_NOTE_THRESHOLD = 5


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--weight-root", default=str(DEFAULT_WEIGHT_ROOT))
    parser.add_argument("--instances", default=str(DEFAULT_INSTANCES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--stroke-counts", nargs="+", type=int, default=list(STROKE_COUNTS)
    )
    parser.add_argument("--betas", nargs="+", type=float, default=list(BETAS))
    parser.add_argument(
        "--instance-floors", nargs="+", default=list(INSTANCE_FLOOR_MODES)
    )
    parser.add_argument(
        "--weight-thresholds", nargs="+", type=float,
        default=list(WEIGHT_THRESHOLDS),
    )
    parser.add_argument(
        "--max-masks-per-part", type=int, default=4,
        help="cap SAM3 applies per noun phrase; bounds the usable n_instances",
    )
    return parser


def element_budget(total_points, beta):
    """Strokes left for the elements once the outline takes its share."""
    return outline_split(total_points, beta)[1]


def load_class(class_name, weight_root, instance_counts, max_masks_per_part):
    table = load_weight_table(class_name, weight_root)
    counts = instance_counts[class_name]
    missing = [name for name in table["elements"] if name not in counts]
    if missing:
        raise KeyError(f"no instance estimate for {class_name}: {missing}")
    return [
        {
            "element": name,
            "weight": entry["weight"],
            "instances": min(counts[name], max_masks_per_part),
            "thin": is_thin(name, entry),
        }
        for name, entry in table["elements"].items() if entry["include"]
    ]


def measure(
    elements, total_points, beta, instance_floor,
    weight_threshold=DEFAULT_WEIGHT_THRESHOLD,
):
    budget = element_budget(total_points, beta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        allocation = allocate_elements(
            [item["weight"] for item in elements],
            budget,
            instance_floor=instance_floor,
            instance_counts=[item["instances"] for item in elements],
            weight_threshold=weight_threshold,
        )
    reached = [
        item for item, count in zip(elements, allocation) if int(count) >= 1
    ]
    missed = [
        item["element"] for item, count in zip(elements, allocation)
        if int(count) < 1
    ]
    reachable = sum(item["weight"] for item in elements if not item["thin"])
    allocated_reachable = sum(
        item["weight"] for item in reached if not item["thin"]
    )
    return {
        "budget": budget,
        "n_allocated": len(reached),
        "allocated_weight": sum(item["weight"] for item in reached),
        "allocated_weight_fraction": (
            sum(item["weight"] for item in reached) / WEIGHT_TOTAL
        ),
        "reachable_weight_fraction": reachable / WEIGHT_TOTAL,
        # The share of the weight a segmenter could reach that the budget does
        # reach. Unlike the raw fraction this can hit 1.0 for every class.
        "allocated_of_reachable": (
            allocated_reachable / reachable if reachable else 1.0
        ),
        "unallocated_elements": "|".join(missed),
    }


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    instance_counts = json.loads(Path(args.instances).read_text(encoding="utf-8"))
    classes = {
        class_name: load_class(
            class_name, args.weight_root, instance_counts, args.max_masks_per_part
        )
        for class_name in args.classes
    }

    rows = []
    for class_name, elements in classes.items():
        thin_weight = sum(item["weight"] for item in elements if item["thin"])
        for instance_floor in args.instance_floors:
            for threshold in args.weight_thresholds:
                for total_points in args.stroke_counts:
                    for beta in args.betas:
                        result = measure(
                            elements, total_points, beta, instance_floor,
                            weight_threshold=threshold,
                        )
                        rows.append({
                            "class_name": class_name,
                            "instance_floor": instance_floor,
                            "weight_threshold": threshold,
                            "n": total_points,
                            "beta": beta,
                            "n_elements_included": len(elements),
                            "thin_weight": thin_weight,
                            **result,
                        })
    write_csv(args.output, rows)

    summary_path = Path(args.output).with_name(
        Path(args.output).stem + "_summary.csv"
    )
    summary = []
    for instance_floor in args.instance_floors:
      for threshold in args.weight_thresholds:
        for total_points in args.stroke_counts:
            for beta in args.betas:
                subset = [
                    row for row in rows
                    if row["instance_floor"] == instance_floor
                    and row["weight_threshold"] == threshold
                    and row["n"] == total_points and row["beta"] == beta
                ]
                summary.append({
                    "instance_floor": instance_floor,
                    "weight_threshold": threshold,
                    "n": total_points,
                    "beta": beta,
                    "budget": subset[0]["budget"],
                    "mean_allocated_weight_fraction": (
                        sum(row["allocated_weight_fraction"] for row in subset)
                        / len(subset)
                    ),
                    "mean_reachable_weight_fraction": (
                        sum(row["reachable_weight_fraction"] for row in subset)
                        / len(subset)
                    ),
                    "mean_allocated_of_reachable": (
                        sum(row["allocated_of_reachable"] for row in subset)
                        / len(subset)
                    ),
                    "min_allocated_weight_fraction": min(
                        row["allocated_weight_fraction"] for row in subset
                    ),
                    "worst_class": min(
                        subset, key=lambda row: row["allocated_weight_fraction"]
                    )["class_name"],
                })
    write_csv(summary_path, summary)
    print(f"wrote {args.output}")
    print(f"wrote {summary_path}")

    print("\nallocated_weight_fraction by class (rows: n x beta)")
    for instance_floor in args.instance_floors:
      for threshold in args.weight_thresholds:
        print(
            f"\ninstance_floor = {instance_floor}, "
            f"weight_threshold = {threshold}"
        )
        header = f"{'n':>3s} {'beta':>5s} {'bud':>4s} " + " ".join(
            f"{name[:8]:>8s}" for name in classes
        ) + f" {'mean':>6s}"
        print(header)
        for total_points in args.stroke_counts:
            for beta in args.betas:
                subset = {
                    row["class_name"]: row for row in rows
                    if row["instance_floor"] == instance_floor
                    and row["weight_threshold"] == threshold
                    and row["n"] == total_points and row["beta"] == beta
                }
                cells = " ".join(
                    f"{subset[name]['allocated_weight_fraction']:8.2f}"
                    for name in classes
                )
                mean = sum(
                    row["allocated_weight_fraction"] for row in subset.values()
                ) / len(subset)
                budget = subset[next(iter(classes))]["budget"]
                print(
                    f"{total_points:3d} {beta:5.2f} {budget:4d} {cells} {mean:6.2f}"
                )

    print("\nthreshold sensitivity (mean over classes)")
    print(f"{'floor':13s} {'n':>3s} {'beta':>5s} " + " ".join(
        f"{'wt=' + str(t):>8s}" for t in args.weight_thresholds
    ))
    for instance_floor in args.instance_floors:
        for total_points in args.stroke_counts:
            for beta in args.betas:
                cells = []
                for threshold in args.weight_thresholds:
                    subset = [
                        row for row in rows
                        if row["instance_floor"] == instance_floor
                        and row["weight_threshold"] == threshold
                        and row["n"] == total_points and row["beta"] == beta
                    ]
                    cells.append(
                        sum(row["allocated_weight_fraction"] for row in subset)
                        / len(subset)
                    )
                flat = "  (no effect)" if len(set(
                    round(value, 9) for value in cells
                )) == 1 else ""
                print(
                    f"{instance_floor:13s} {total_points:3d} {beta:5.2f} "
                    + " ".join(f"{value:8.3f}" for value in cells) + flat
                )

    print(
        "\nallocated_of_reachable by class, ignoring thin elements "
        f"(instance_floor = none, weight_threshold = {args.weight_thresholds[0]})"
    )
    header = f"{'n':>3s} {'beta':>5s} {'bud':>4s} " + " ".join(
        f"{name[:8]:>8s}" for name in classes
    ) + f" {'mean':>6s}"
    print(header)
    for total_points in args.stroke_counts:
        for beta in args.betas:
            subset = {
                row["class_name"]: row for row in rows
                if row["instance_floor"] == "none"
                and row["weight_threshold"] == args.weight_thresholds[0]
                and row["n"] == total_points and row["beta"] == beta
            }
            if not subset:
                continue
            cells = " ".join(
                f"{subset[name]['allocated_of_reachable']:8.2f}"
                for name in classes
            )
            mean = sum(
                row["allocated_of_reachable"] for row in subset.values()
            ) / len(subset)
            budget = subset[next(iter(classes))]["budget"]
            print(f"{total_points:3d} {beta:5.2f} {budget:4d} {cells} {mean:6.2f}")

    print(
        "\nceiling from thin elements "
        "(weight deliberately not drawn, not weight that cannot be segmented)"
    )
    for class_name, elements in classes.items():
        thin = [item for item in elements if item["thin"]]
        thin_weight = sum(item["weight"] for item in thin)
        if thin_weight >= THIN_NOTE_THRESHOLD:
            print(
                f"  {class_name:10s} ceiling {1 - thin_weight / WEIGHT_TOTAL:.2f} "
                f"— {thin_weight} of the weight sits on "
                f"{', '.join(item['element'] for item in thin)}. "
                "A low fraction here is a missing reference layer, not a "
                "failed allocation."
            )
    below = [
        name for name, elements in classes.items()
        if 0 < sum(item["weight"] for item in elements if item["thin"])
        < THIN_NOTE_THRESHOLD
    ]
    if below:
        print(f"  minor thin weight, no ceiling note: {', '.join(below)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
