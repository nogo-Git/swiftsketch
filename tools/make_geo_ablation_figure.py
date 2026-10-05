"""Figure: the geometry-loss ablation at n = 16, seed 0, one image per row.

Columns are the input, ControlSketch, the proposed method (D0b v2) and the
ablations A (no SDS), B (position term only) and C (coverage term only).

Images are not hand-picked: for each class the evaluation image with the
smallest number is used, and the classes are the first --classes in
alphabetical order. Each sketch is the one the evaluator scored, read from the
condition's scores CSV, so the composite D0b v2 set resolves to the run used.
"""

import argparse
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_geo_ablation as ablation  # noqa: E402
from make_n_grid_figure import (  # noqa: E402
    CELL, FONT, GAP, HEADER_H, centered_text, load_cell, paste_framed)

DEFAULT_OUTPUT = ablation.ANALYSIS / "figure_geo_ablation/geo_ablation_n16.png"
N = 16
COLUMNS = (("CS", "ControlSketch"), ("D0b", "提案手法"), ("A", "A：SDSなし"),
           ("B", "B：位置項のみ"), ("C", "C：被覆項のみ"))


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, default=5)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser


def sketches(label):
    """{sample_id: final_sketch.png} of one condition at n = 16."""
    prefix, tag, _ = ablation.condition(N, label)
    path = ablation.ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    return {r["sample_id"]: Path(r["sketch_image"]) for r in ablation.grid.rows_of(path)}


def select_images(samples, classes):
    """Smallest-numbered image of each of the first `classes` classes."""
    by_class = {}
    for sample in samples:
        name, number = re.fullmatch(r"(.+)_(\d+)", sample).groups()
        by_class.setdefault(name, []).append((int(number), sample))
    return [min(by_class[name])[1] for name in sorted(by_class)[:classes]]


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    paths = {label: sketches(label) for label, _ in COLUMNS}
    common = set.intersection(*(set(p) for p in paths.values()))
    images = select_images(common, args.classes)

    font = ImageFont.truetype(FONT, 30, index=0)
    columns = 1 + len(COLUMNS)
    width = columns * CELL + (columns + 1) * GAP
    height = HEADER_H + len(images) * CELL + len(images) * GAP
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for col, text in enumerate(["入力"] + [label for _, label in COLUMNS]):
        x = GAP + col * (CELL + GAP)
        centered_text(draw, (x, 0, x + CELL, HEADER_H), text, font)
    for row, sample in enumerate(images):
        y = HEADER_H + row * (CELL + GAP)
        reference = paths["D0b"][sample].parent / "input.png"
        cells = [reference] + [paths[label][sample] for label, _ in COLUMNS]
        for col, path in enumerate(cells):
            paste_framed(canvas, load_cell(path), GAP + col * (CELL + GAP), y)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"wrote {output}: {', '.join(images)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
