"""Turn stage-1 run directories into the CSV the evaluator already consumes.

The evaluator is left untouched so the numbers stay comparable with the
seventeen-method study: it keeps reading `reference_image, sketch_image,
class_name, stroke_count`, and this adapter supplies those columns.

reference_image is each run's input.png. That is the original coordinate frame,
and the final sketch is transformed back into it before being written
(object_sketching.increase_object_size), so the pair shares a frame even for
the 39 of 50 images that are reframed for optimisation.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "ControlSketch/output_stage1"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/stage1_eval_inputs"
CONDITIONS = ("D0", "D0c", "D0b", "D1")


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    return parser


def collect(runs_root, condition):
    rows, missing = [], []
    for meta_path in sorted(Path(runs_root, condition).glob("*/*/*/meta.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        reference = run_dir / "input.png"
        sketch = run_dir / "final_sketch.png"
        if not (reference.is_file() and sketch.is_file()):
            missing.append(str(run_dir))
            continue
        rows.append({
            "reference_image": str(reference.resolve()),
            "sketch_image": str(sketch.resolve()),
            "class_name": meta["class"],
            "stroke_count": int(meta["n"]),
            # compute_xdog_perceptual_scores.py keys its rows by sample_id.
            "sample_id": meta["image_id"],
        })
    return rows, missing


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "reference_image", "sketch_image", "class_name", "stroke_count",
        "sample_id",
    ]
    problems = 0
    for condition in args.conditions:
        rows, missing = collect(args.runs, condition)
        path = out_dir / f"{condition}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{condition:4s} {len(rows):3d} pairs -> {path}")
        for run_dir in missing:
            problems += 1
            print(f"  incomplete run, skipped: {run_dir}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
