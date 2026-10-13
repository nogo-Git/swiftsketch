"""Paper figure (Sec. 5.5): n = 16, seed 0, one image per row, five columns:
input, ControlSketch, + geometry loss, proposed initialization only (C3),
proposed method. Based on make_review_c2c3_figure.py, without the C2 column,
without the row selection (four of the five images that script chose; house_7
is left out),
and with Japanese column labels (10 pt) under the grid in Noto Sans CJK JP, the font
of Fig. 3. The width fits a figure* (about 16.5 cm).

The font file is not installed on every host (npalgpu02 has it); pass
--font if it lives elsewhere.

Writes paper/fig/init_only_v4.{pdf,png}; if either exists, init_only_v4_2, _3, ...
is used instead, so no file is overwritten.

Usage: python tools/make_init_only_figure_v4.py [--images a_1 b_2 ...]
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
REVIEW = ROOT / "outputs/review_c2c3/analysis"
OUT_DIR = ROOT / "paper/fig"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
IMAGES = ("flower_0", "airplane_7", "teapot_2", "horse_8")
CM = 1 / 2.54
# (key, column label, eval inputs CSV with the scored sketch of each image)
METHODS = (
    ("CS", "ControlSketch", ANALYSIS / "v2_kmeans_p4_eval_inputs/KM_n16_s0.csv"),
    ("geo", "＋幾何", ANALYSIS / "v2_kmgeo_p2_eval_inputs/KMgeo_n16_s0.csv"),
    ("C3", "初期配置のみ", REVIEW / "C3_eval_inputs/C3_n16_s0.csv"),
    ("proposed", "提案手法", ANALYSIS / "v2_d0b_s0_eval_inputs/D0b_n16_s0.csv"),
)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def free_stem(out_dir, name):
    """out_dir/name, or name_2, name_3, ... when a .pdf or .png already exists."""
    stem, k = out_dir / name, 1
    while stem.with_suffix(".pdf").exists() or stem.with_suffix(".png").exists():
        k += 1
        stem = out_dir / f"{name}_{k}"
    return stem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", default=list(IMAGES))
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--font", default=FONT)
    args = parser.parse_args(argv)
    if not Path(args.font).exists():
        parser.error(f"font not found: {args.font}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = {key: {r["sample_id"]: r for r in rows_of(path)} for key, _, path in METHODS}
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    font = FontProperties(fname=args.font, size=10)
    n_cols, n_rows = 1 + len(METHODS), len(args.images)
    cell, gap, label_h = 3.18 * CM, 0.08 * CM, 0.5 * CM
    width = n_cols * cell + (n_cols + 1) * gap
    height = n_rows * cell + (n_rows + 1) * gap + label_h
    fig = plt.figure(figsize=(width, height))
    labels = ["入力画像"] + [label for _, label, _ in METHODS]
    for r, sample in enumerate(args.images):
        cells = [Path(entries["proposed"][sample]["reference_image"])]
        cells += [Path(entries[key][sample]["sketch_image"]) for key, _, _ in METHODS]
        for c, path in enumerate(cells):
            left = (gap + c * (cell + gap)) / width
            bottom = (label_h + gap + (n_rows - 1 - r) * (cell + gap)) / height
            ax = fig.add_axes([left, bottom, cell / width, cell / height])
            ax.imshow(np.asarray(Image.open(path).convert("RGB")), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("0.75")
                spine.set_linewidth(0.5)
    for c, text in enumerate(labels):
        x = (gap + c * (cell + gap) + cell / 2) / width
        fig.text(x, (label_h - 0.08 * CM) / height, text, ha="center", va="top",
                 fontproperties=font)
    stem = free_stem(out_dir, "init_only_v4")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png  {width / CM:.2f} x {height / CM:.2f} cm  "
          f"rows: {', '.join(args.images)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
