"""Edge precision, recall and F at a distance tolerance sigma.

No implementation of this metric existed in either repository, so it is defined
here. The definition, in full:

    Reference edges  E = { p : TEED(p) > threshold } intersected with the
                         object foreground, in the ORIGINAL coordinate frame.
    Sketch ink       S = skeleton( final_sketch.png darker than ink_threshold ).
                         Skeletonised so the value does not depend on the
                         rasterised stroke width.

    P_sigma = |{ s in S : dist(s, E) <= sigma }| / |S|
    R_sigma = |{ e in E : dist(e, S) <= sigma }| / |E|
    F_sigma = 2 P R / (P + R)

The reference is TEED, the same edge map the seventeen-method study uses, and
deliberately NOT the element mask boundaries that drive the loss: scoring
against the loss's own reference would hand the conditions that receive more
element masks a structural advantage.

Both images live in the original frame -- final_sketch.png is transformed back
by object_sketching.increase_object_size -- so no reframe is applied here.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from element_analysis_common import write_csv  # noqa: E402

DEFAULT_INPUTS = ROOT / "outputs/analysis/stage1_eval_inputs"
DEFAULT_TEED = Path.home() / "sketch/eval/teed_images"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/stage1_edge_prf.csv"
SIGMAS = (1.0, 2.0, 4.0, 8.0)
EDGE_THRESHOLD = 0.25
INK_THRESHOLD = 0.5


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=str(DEFAULT_INPUTS))
    parser.add_argument("--teed", default=str(DEFAULT_TEED))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--conditions", nargs="+",
                        default=["D0", "D0c", "D0b", "D1"])
    parser.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMAS))
    parser.add_argument(
        "--edge-threshold", type=float, default=EDGE_THRESHOLD,
        help="TEED probability above which a pixel counts as a reference edge",
    )
    parser.add_argument(
        "--ink-threshold", type=float, default=INK_THRESHOLD,
        help="sketch intensity below which a pixel counts as ink",
    )
    parser.add_argument(
        "--no-thinning", action="store_true",
        help="measure the rasterised strokes instead of their skeleton; the "
             "result then depends on the stroke width",
    )
    parser.add_argument(
        "--empty-policy", choices=("exclude", "zero"), default="exclude",
        help="what to do when the sketch or the reference has no pixels, so "
             "a ratio has no denominator",
    )
    return parser


def load_reference(teed_root, class_name, sample_id, size, threshold):
    """TEED probability for one image, thresholded in the original frame."""
    path = Path(teed_root) / class_name / f"{sample_id}_teed.png"
    if not path.is_file():
        return None
    image = Image.open(path).convert("L")
    if image.size != (size[1], size[0]):
        image = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    # TEED is saved dark-on-white; invert to an edge probability.
    probability = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
    return probability > threshold


def load_ink(path, threshold, thinning):
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    ink = image < threshold
    return skeletonize(ink) if thinning and ink.any() else ink


def prf(sketch, reference, sigma):
    """Precision, recall and F for one image at one tolerance."""
    n_sketch, n_reference = int(sketch.sum()), int(reference.sum())
    if n_sketch == 0 or n_reference == 0:
        return None
    near_reference = distance_transform_edt(~reference) <= sigma
    near_sketch = distance_transform_edt(~sketch) <= sigma
    precision = int((sketch & near_reference).sum()) / n_sketch
    recall = int((reference & near_sketch).sum()) / n_reference
    f_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )
    return {
        "n_sketch_px": n_sketch, "n_reference_px": n_reference,
        "precision": precision, "recall": recall, "f_score": f_score,
    }


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    import csv as csv_module

    rows, skipped = [], []
    for condition in args.conditions:
        path = Path(args.inputs) / f"{condition}.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            entries = list(csv_module.DictReader(stream))
        for entry in entries:
            sketch_path = Path(entry["sketch_image"])
            sketch = load_ink(
                sketch_path, args.ink_threshold, not args.no_thinning
            )
            reference = load_reference(
                args.teed, entry["class_name"], entry["sample_id"],
                sketch.shape, args.edge_threshold,
            )
            if reference is None:
                skipped.append((condition, entry["sample_id"], "no TEED map"))
                continue
            for sigma in args.sigmas:
                measured = prf(sketch, reference, sigma)
                if measured is None:
                    skipped.append(
                        (condition, entry["sample_id"], "empty sketch or reference")
                    )
                    if args.empty_policy == "exclude":
                        continue
                    measured = {
                        "n_sketch_px": int(sketch.sum()),
                        "n_reference_px": int(reference.sum()),
                        "precision": 0.0, "recall": 0.0, "f_score": 0.0,
                    }
                rows.append({
                    "condition": condition,
                    "class_name": entry["class_name"],
                    "sample_id": entry["sample_id"],
                    "sigma": sigma,
                    "thinning": not args.no_thinning,
                    "edge_threshold": args.edge_threshold,
                    "ink_threshold": args.ink_threshold,
                    **measured,
                })
    write_csv(args.output, rows)
    print(f"wrote {args.output}  ({len(rows)} rows)")
    if skipped:
        print(f"skipped {len(skipped)} image-sigma pairs "
              f"(policy: {args.empty_policy}):")
        for item in skipped[:10]:
            print(f"  {item[0]} {item[1]}: {item[2]}")
    else:
        print("no image was skipped: every sketch and reference had pixels")

    print(f"\nF_sigma by condition "
          f"(thinning={not args.no_thinning}, edge_threshold="
          f"{args.edge_threshold}, ink_threshold={args.ink_threshold})")
    header = f"{'cond':5s} " + " ".join(
        f"{'P' + str(s):>6s} {'R' + str(s):>6s} {'F' + str(s):>6s}"
        for s in args.sigmas
    )
    print(header)
    for condition in args.conditions:
        cells = []
        for sigma in args.sigmas:
            subset = [
                r for r in rows
                if r["condition"] == condition and r["sigma"] == sigma
            ]
            if not subset:
                cells.append(f"{'-':>6s} {'-':>6s} {'-':>6s}")
                continue
            cells.append(
                f"{sum(r['precision'] for r in subset)/len(subset):6.3f} "
                f"{sum(r['recall'] for r in subset)/len(subset):6.3f} "
                f"{sum(r['f_score'] for r in subset)/len(subset):6.3f}"
            )
        print(f"{condition:5s} " + " ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
