"""How much of a sketch sits on the object silhouette rather than inside it.

recognition_score fell in every condition that draws more elements. Two
readings: the interior lines themselves confuse the classifier (A), or the
stroke budget moved off the silhouette and the outline thinned (B). This
measures the second directly, so the first can be inferred by elimination.

The foreground comes from the sample npz, which is stored in the original
coordinate frame and matches input.png and final_sketch.png exactly.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from element_analysis_common import write_csv  # noqa: E402

DEFAULT_INPUTS = ROOT / "outputs/analysis/stage1_eval_inputs"
DEFAULT_SAMPLES = ROOT / "SDXL_samples"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/stage1_silhouette_share.csv"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=str(DEFAULT_INPUTS))
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--conditions", nargs="+",
                        default=["D0", "D0c", "D0b", "D1"])
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--ink-threshold", type=float, default=0.5)
    return parser


def silhouette(mask):
    """One-pixel inner boundary of the foreground."""
    binary = mask > 0
    return binary & ~binary_erosion(binary, np.ones((3, 3), dtype=bool))


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    rows = []
    for condition in args.conditions:
        path = Path(args.inputs) / f"{condition}.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            entries = list(csv.DictReader(stream))
        for entry in entries:
            npz = (Path(args.samples) / entry["class_name"]
                   / f"{entry['sample_id']}.npz")
            mask = np.load(npz, allow_pickle=True)["mask"]
            edge = silhouette(mask)
            image = np.asarray(
                Image.open(entry["sketch_image"]).convert("L"), dtype=np.float32
            ) / 255.0
            ink = image < args.ink_threshold
            ink = skeletonize(ink) if ink.any() else ink
            near = distance_transform_edt(~edge) <= args.sigma
            n_ink = int(ink.sum())
            n_near = int((ink & near).sum())
            rows.append({
                "condition": condition,
                "class_name": entry["class_name"],
                "sample_id": entry["sample_id"],
                "sigma": args.sigma,
                "n_ink_px": n_ink,
                "n_ink_near_silhouette": n_near,
                "silhouette_share": n_near / n_ink if n_ink else "",
                "n_silhouette_px": int(edge.sum()),
                "silhouette_covered": (
                    int((edge & (distance_transform_edt(~ink) <= args.sigma)).sum())
                    / max(int(edge.sum()), 1)
                ),
            })
    write_csv(args.output, rows)
    print(f"wrote {args.output}  ({len(rows)} rows)")

    print(f"\nink on the silhouette, sigma={args.sigma}")
    print(f"{'cond':5s} {'ink px':>8s} {'near px':>8s} {'share':>7s} "
          f"{'silhouette covered':>19s}")
    base = {}
    for condition in args.conditions:
        subset = [r for r in rows if r["condition"] == condition]
        ink = sum(r["n_ink_px"] for r in subset) / len(subset)
        near = sum(r["n_ink_near_silhouette"] for r in subset) / len(subset)
        share = sum(r["silhouette_share"] for r in subset) / len(subset)
        covered = sum(r["silhouette_covered"] for r in subset) / len(subset)
        base[condition] = (ink, near, share, covered)
        print(f"{condition:5s} {ink:8.0f} {near:8.0f} {share:7.3f} {covered:19.3f}")
    first = args.conditions[0]
    print(f"\ndelta vs {first}")
    for condition in args.conditions[1:]:
        a, b = base[first], base[condition]
        print(f"  {condition:5s} ink {b[0]-a[0]:+7.0f}  near {b[1]-a[1]:+7.0f}  "
              f"share {b[2]-a[2]:+.3f}  covered {b[3]-a[3]:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
