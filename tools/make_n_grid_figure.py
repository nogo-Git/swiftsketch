"""Figure: one image across stroke budget (rows) and condition (columns).

Rows are n = 16 / 24 / 32, columns are D0 (baseline), D0b (every element) and
D1 (every element, no per-element floor). All cells are beta = 0.5, seed 0, so
the only differences within a figure are n and the condition. The reference
image sits to the left of the grid.
"""

import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "ControlSketch"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/analysis/figure_n_grid"
# n -> output root; each holds D0/D0b/D1 at seed 0, beta 0.5.
N_RUNS = {16: "output_stage1", 24: "output_stage3_n", 32: "output_stage4_n32"}
CONDITIONS = (("D0", "従来（D0）"), ("D0b", "要素追加（D0b）"), ("D1", "配分変更（D1）"))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CELL = 512
GAP = 6
ROW_LABEL_W = 110
HEADER_H = 56
BORDER = (200, 200, 200)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="image ids, e.g. bicycle_7")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def run_dir(n, condition, image_id):
    object_name = image_id.rsplit("_", 1)[0]
    return (RUNS / N_RUNS[n] / condition / object_name / image_id
            / f"{image_id}_{n}_strokes_{condition}")


def load_cell(path):
    image = Image.open(path).convert("RGB")
    if image.size != (CELL, CELL):
        image = image.resize((CELL, CELL), Image.LANCZOS)
    return image


def paste_framed(canvas, image, x, y):
    canvas.paste(image, (x, y))
    ImageDraw.Draw(canvas).rectangle(
        [x - 1, y - 1, x + CELL, y + CELL], outline=BORDER, width=1)


def centered_text(draw, box, text, font):
    left, top, right, bottom = box
    tl, tt, tr, tb = draw.textbbox((0, 0), text, font=font)
    draw.text((left + (right - left - (tr - tl)) / 2 - tl,
               top + (bottom - top - (tb - tt)) / 2 - tt),
              text, fill=(0, 0, 0), font=font)


def build_figure(image_id):
    font = ImageFont.truetype(FONT, 30, index=0)
    rows = sorted(N_RUNS)
    grid_x = CELL + GAP * 3 + ROW_LABEL_W
    width = grid_x + len(CONDITIONS) * CELL + (len(CONDITIONS) - 1) * GAP + GAP
    height = HEADER_H + len(rows) * CELL + (len(rows) - 1) * GAP + GAP
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    # Every run was made from the same reference; take it from the first.
    reference = load_cell(run_dir(rows[0], CONDITIONS[0][0], image_id) / "input.png")
    ref_y = HEADER_H + (len(rows) * CELL + (len(rows) - 1) * GAP - CELL) // 2
    centered_text(draw, (GAP, ref_y - HEADER_H, GAP + CELL, ref_y),
                  f"入力（{image_id}）", font)
    paste_framed(canvas, reference, GAP, ref_y)

    for col, (_, label) in enumerate(CONDITIONS):
        x = grid_x + col * (CELL + GAP)
        centered_text(draw, (x, 0, x + CELL, HEADER_H), label, font)
    for row, n in enumerate(rows):
        y = HEADER_H + row * (CELL + GAP)
        centered_text(draw, (CELL + GAP * 2, y, grid_x - GAP, y + CELL),
                      f"n = {n}", font)
        for col, (condition, _) in enumerate(CONDITIONS):
            path = run_dir(n, condition, image_id) / "final_sketch.png"
            paste_framed(canvas, load_cell(path), grid_x + col * (CELL + GAP), y)
    return canvas


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for image_id in args.images:
        path = output_dir / f"n_grid_{image_id}.png"
        build_figure(image_id).save(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
