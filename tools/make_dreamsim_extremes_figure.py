"""Figure: the images where D0b v2 loses and wins most on DreamSIM, per n.

Images are ranked by the 3-seed mean of ΔDreamSIM = D0b v2 − ControlSketch
(K-Means, v2 phase 4) from perceptual_v2/kmeans_vs_d0b_per_image.csv. The top
block holds the K largest (D0b v2 worse), the bottom block the K smallest
(D0b v2 better). Columns: the input, the XDoG edge map exactly as MS-SSIM sees
it (256 px, stretch, default XDoG parameters), then ControlSketch and D0b v2 at
seed 0. Under each sketch: its seed-0 DreamSIM / MS-SSIM; under the row label:
the 3-seed mean Δ for both metrics.
"""

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_similarity_metrics import XDoGConfig, make_xdog_edge_map, resize_image  # noqa: E402

ANALYSIS = ROOT / "outputs/analysis"
DEFAULT_CSV = ANALYSIS / "perceptual_v2/kmeans_vs_d0b_per_image.csv"
DEFAULT_OUTPUT_DIR = ANALYSIS / "figure_dreamsim_extremes"
METHODS = ("ControlSketch", "D0b v2")
COLUMNS = ("Input", "XDoG (MS-SSIM reference)", "ControlSketch (seed 0)", "D0b v2 (seed 0)")
# Latin labels: npalgpu01 has no CJK font installed.
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CELL = 320
GAP = 6
LABEL_W = 250
HEADER_H = 50
CAPTION_H = 34
BLOCK_H = 46
BORDER = (200, 200, 200)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-image-csv", default=str(DEFAULT_CSV))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--ns", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--k", type=int, default=5)
    return parser


def load(path):
    """{n: {sample_id: {method: {seed: row}}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            out[int(row["n"])][row["sample_id"]][row["method"]][int(row["seed"])] = row
    return out


def mean_delta(runs, metric):
    seeds = sorted(set(runs[METHODS[0]]) & set(runs[METHODS[1]]))
    if len(seeds) != 3:
        raise ValueError(f"expected 3 paired seeds, got {seeds}")
    return st.mean(float(runs[METHODS[1]][s][metric]) - float(runs[METHODS[0]][s][metric])
                   for s in seeds)


def select(by_image, k):
    ranked = sorted(by_image, key=lambda sid: mean_delta(by_image[sid], "dreamsim"), reverse=True)
    return ranked[:k], ranked[::-1][:k]


def cell_images(runs):
    sketch = {m: Path(runs[m][0]["sketch_image"]) for m in METHODS}
    reference = sketch[METHODS[0]].with_name("input.png")
    other = sketch[METHODS[1]].with_name("input.png")
    if reference.read_bytes() != other.read_bytes():
        raise ValueError(f"{reference} and {other} differ")
    rgb = Image.open(reference).convert("RGB")
    xdog = make_xdog_edge_map(resize_image(rgb, 256, "stretch"), XDoGConfig()).convert("RGB")
    images = [rgb, xdog] + [Image.open(sketch[m]).convert("RGB") for m in METHODS]
    return [im.resize((CELL, CELL), Image.LANCZOS) for im in images]


def centered_text(draw, box, text, font):
    left, top, right, bottom = box
    tl, tt, tr, tb = draw.textbbox((0, 0), text, font=font)
    draw.text((left + (right - left - (tr - tl)) / 2 - tl,
               top + (bottom - top - (tb - tt)) / 2 - tt), text, fill=(0, 0, 0), font=font)


def render(n, blocks, data, path):
    font = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 18)
    row_h = CELL + CAPTION_H
    width = LABEL_W + len(COLUMNS) * (CELL + GAP)
    height = HEADER_H + sum(BLOCK_H + len(ids) * (row_h + GAP) for _, ids in blocks)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for c, label in enumerate(COLUMNS):
        x = LABEL_W + c * (CELL + GAP)
        centered_text(draw, (x, 0, x + CELL, HEADER_H), label, font)
    y = HEADER_H
    for title, ids in blocks:
        draw.text((8, y + 10), title, fill=(0, 0, 0), font=font)
        y += BLOCK_H
        for sid in ids:
            runs = data[sid]
            d_ds, d_ms = mean_delta(runs, "dreamsim"), mean_delta(runs, "ms_ssim")
            draw.multiline_text(
                (8, y + CELL / 2 - 50),
                f"{sid}\nΔDreamSIM {d_ds:+.4f}\nΔMS-SSIM {d_ms:+.4f}\n(3-seed mean)",
                fill=(0, 0, 0), font=small, spacing=6)
            for c, image in enumerate(cell_images(runs)):
                x = LABEL_W + c * (CELL + GAP)
                canvas.paste(image, (x, y))
                draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), outline=BORDER)
                if c >= 2:
                    row = runs[METHODS[c - 2]][0]
                    centered_text(draw, (x, y + CELL, x + CELL, y + row_h),
                                  f"DreamSIM {float(row['dreamsim']):.3f} / "
                                  f"MS-SSIM {float(row['ms_ssim']):.3f}", small)
            y += row_h + GAP
    canvas.save(path)


def main():
    args = build_arg_parser().parse_args()
    data = load(args.per_image_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in args.ns:
        worst, best = select(data[n], args.k)
        blocks = [(f"n = {n}: {args.k} largest ΔDreamSIM (D0b v2 worse)", worst),
                  (f"n = {n}: {args.k} smallest ΔDreamSIM (D0b v2 better)", best)]
        path = out_dir / f"dreamsim_extremes_n{n}.png"
        render(n, blocks, data[n], path)
        print(path)
        for title, ids in blocks:
            print(" ", title)
            for sid in ids:
                print(f"    {sid:12s} ΔDreamSIM {mean_delta(data[n][sid], 'dreamsim'):+.4f}"
                      f"  ΔMS-SSIM {mean_delta(data[n][sid], 'ms_ssim'):+.4f}"
                      f"  Δink_px {mean_delta(data[n][sid], 'ink_px'):+8.1f}"
                      f"  ΔR4 {mean_delta(data[n][sid], 'R4'):+.3f}")


if __name__ == "__main__":
    main()
