"""Figure: bicycle/saddle, the element the generator never asked for.

Across all seventeen methods the saddle was drawn in 4.4% of sketches. The
enumeration cache shows the VLM never listed it on any of the five bicycle
images, so SAM3 was never asked. When it is asked, it answers on 5 of 5 with a
median score of 0.84. The figure puts D0 (the VLM's element set) next to D1
(every element) on the three images where the saddle is visible in the
reference and was not lost to SAM3.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "ControlSketch/output_stage1"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/figure_saddle.png"
IMAGES = ("bicycle_4", "bicycle_7", "bicycle_10")
PANEL = 360


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--images", nargs="+", default=list(IMAGES))
    parser.add_argument("--conditions", nargs="+", default=["D0", "D1"])
    return parser


def run_dir(runs, condition, image_id):
    return (Path(runs) / condition / "bicycle" / image_id
            / f"{image_id}_16_strokes_{condition}")


def panel(path, caption, subcaption=""):
    image = cv2.imread(str(path))
    if image is None:
        image = np.full((PANEL, PANEL, 3), 255, dtype=np.uint8)
    image = cv2.resize(image, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
    bar = np.zeros((38, PANEL, 3), dtype=np.uint8)
    cv2.putText(bar, caption[:46], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, subcaption[:52], (5, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (170, 200, 255), 1, cv2.LINE_AA)
    return np.vstack([image, bar])


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    rows = []
    for image_id in args.images:
        tiles = []
        reference = run_dir(args.runs, args.conditions[0], image_id) / "input.png"
        tiles.append(panel(reference, f"{image_id}  reference", ""))
        for condition in args.conditions:
            directory = run_dir(args.runs, condition, image_id)
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            kept = [p["name"] for p in meta["sam_retained_parts"]]
            has = "saddle" in kept or "seat" in kept
            tiles.append(panel(
                directory / "final_sketch.png",
                f"{condition}  {len(kept)} elements"
                f"{'   SADDLE PRESENT' if has else ''}",
                ", ".join(kept)[:52],
            ))
            print(f"{image_id} {condition}: saddle={'yes' if has else 'no '} "
                  f"kept={kept}")
        rows.append(np.hstack(tiles))
    sheet = np.vstack(rows)
    header = np.zeros((34, sheet.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        header,
        "bicycle/saddle: never enumerated by the VLM (0/5), returned by SAM3 "
        "on 5/5 at median score 0.84",
        (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 120), 1, cv2.LINE_AA)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.vstack([header, sheet]))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
