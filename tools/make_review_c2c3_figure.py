"""Slide figure: n = 16, seed 0, one image per row, six columns:
input, ControlSketch, + geometry loss, proposed initialization only (C3),
uniform weights (C2), proposed method. Column labels go under the grid; only
ASCII text and the DejaVu Sans font are used.

Rows are chosen by a rule, not by hand. The element contours of an image are
the boundaries of its element masks (SAM3, the set every run of the proposed
method uses, read from the C2 run's semantic cache and mapped back to the
original frame with the run's scale_w/scale_h/original_center_x/y, as
final_sketch.png is), minus everything within 4 px of the object outline (the
foreground boundary of the SDXL mask): what is left are the contours of eyes,
ears, windows, ... inside the object. For every method the recall at 4 px of
these contours by the thinned sketch is measured (R4_el), and an image scores

    score = max - min of R4_el over the five methods

so it ranks high when the methods differ on the element contours; differences
on the outline do not enter. Images with fewer than 300 element-contour pixels
are skipped. The --rows best images are taken, at most one per class. Every
image's numbers, with the outline recall R4_out for reference, go to
selection.csv. The masks are the proposed method's own element reference, so
they say where the elements are, not which method is better; the score counts
a difference in either direction.

Writes outputs/analysis/review_c2c3/review_c2c3_n16.{pdf,png} and selection.csv.

Usage: python tools/make_review_c2c3_figure.py [--rows 5] [--images a_1 b_2 ...]
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_erosion, distance_transform_edt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
REVIEW = ROOT / "outputs/review_c2c3/analysis"
SAMPLES = ROOT / "SDXL_samples"
OUT_DIR = ANALYSIS / "review_c2c3"
SIGMA = 4.0
CM = 1 / 2.54
# (key, column label, eval inputs CSV with the scored sketch of each image)
METHODS = (
    ("CS", "ControlSketch", ANALYSIS / "v2_kmeans_p4_eval_inputs/KM_n16_s0.csv"),
    ("geo", "+ Geometry loss", ANALYSIS / "v2_kmgeo_p2_eval_inputs/KMgeo_n16_s0.csv"),
    ("C3", "Proposed init\nonly (C3)", REVIEW / "C3_eval_inputs/C3_n16_s0.csv"),
    ("C2", "Uniform\nweights (C2)", REVIEW / "C2_eval_inputs/C2_n16_s0.csv"),
    ("proposed", "Proposed", ANALYSIS / "v2_d0b_s0_eval_inputs/D0b_n16_s0.csv"),
)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def to_original(mask, config):
    """Element mask from the optimization frame to the original frame.

    A run whose object was not resized has no scale_w in its config; its two
    frames are the same.
    """
    if "scale_w" not in config:
        return mask > 0
    height, width = mask.shape
    yo, xo = np.mgrid[0:height, 0:width].astype(np.float64) + 0.5
    xr = (xo - config["original_center_x"] * width) * config["scale_w"] + width / 2
    yr = (yo - config["original_center_y"] * height) * config["scale_h"] + height / 2
    xi, yi = np.floor(xr).astype(int), np.floor(yr).astype(int)
    inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    out = np.zeros(mask.shape, dtype=bool)
    out[inside] = mask[yi[inside], xi[inside]] > 0
    return out


def element_contours(entry):
    """Element-mask boundaries farther than 4 px from the object outline."""
    sample = entry["sample_id"]
    run = Path(glob.glob(str(ROOT / f"outputs/review_c2c3/runs/C2_n16_s0/{entry['class_name']}"
                                    f"/{sample}/*/meta.json"))[0]).parent
    meta = __import__("json").loads((run / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run / "config.npy", allow_pickle=True).item()
    masks = np.load(run.parents[3] / "_semantic_cache" / meta["cache_hash"]
                    / f"masks_{meta['segmentation_key']}.npz")
    used = {p["name"] for p in meta["effective_parts"] if p["name"] != "outline"}
    names = list(masks["names"])
    contours = None
    for index, name in enumerate(names):
        if name not in used:
            continue
        mask = to_original(masks[f"mask_{index:04d}"], config)
        edge = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
        contours = edge if contours is None else contours | edge
    fg = np.load(SAMPLES / entry["class_name"] / f"{sample}.npz", allow_pickle=True)["mask"] > 0
    outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
    near_outline = distance_transform_edt(~outline) <= SIGMA
    return contours & ~near_outline, outline


def recalls(entry, contours, outline):
    """R4_el (element contours) and R4_out (outline) of one sketch."""
    ink = load_ink(Path(entry["sketch_image"]), INK_THRESHOLD, True)
    near_ink = distance_transform_edt(~ink) <= SIGMA
    return (float((contours & near_ink).sum() / max(contours.sum(), 1)),
            float((outline & near_ink).sum() / max(outline.sum(), 1)))


def select(entries, n_rows):
    """Score every image; the best n_rows, one per class."""
    table = []
    for sample in sorted(entries["proposed"]):
        contours, outline = element_contours(entries["proposed"][sample])
        row = {"image": sample, "class": entries["proposed"][sample]["class_name"],
               "element_contour_px": int(contours.sum())}
        for key, _, _ in METHODS:
            row[f"R4_el_{key}"], row[f"R4_out_{key}"] = recalls(entries[key][sample],
                                                                contours, outline)
        r_el = [row[f"R4_el_{k}"] for k, _, _ in METHODS]
        r_out = [row[f"R4_out_{k}"] for k, _, _ in METHODS]
        row["range_R4_out"] = max(r_out) - min(r_out)
        row["score"] = max(r_el) - min(r_el) if row["element_contour_px"] >= 300 else float("nan")
        table.append(row)
    table.sort(key=lambda r: -r["score"] if r["score"] == r["score"] else 1)
    chosen, classes = [], set()
    for row in table:
        if row["score"] != row["score"]:
            break
        if row["class"] not in classes:
            chosen.append(row["image"])
            classes.add(row["class"])
        if len(chosen) == n_rows:
            break
    for rank, row in enumerate(table, 1):
        row["rank"] = rank
        row["selected"] = row["image"] in chosen
    return chosen, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--images", nargs="+", help="use these images instead of the rule")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = {key: {r["sample_id"]: r for r in rows_of(path)} for key, _, path in METHODS}
    chosen, table = select(entries, args.rows)
    with (out_dir / "selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    images = args.images or chosen

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    n_cols, n_rows = 1 + len(METHODS), len(images)
    cell, gap, label_h = 2.6 * CM, 0.08 * CM, 0.75 * CM
    width = n_cols * cell + (n_cols + 1) * gap
    height = n_rows * cell + (n_rows + 1) * gap + label_h
    fig = plt.figure(figsize=(width, height))
    labels = ["Input"] + [label for _, label, _ in METHODS]
    for r, sample in enumerate(images):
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
                 linespacing=1.1)
    stem = out_dir / "review_c2c3_n16"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png  rows: {', '.join(images)}")
    for row in table[:12]:
        print(f"{row['rank']:2d} {row['image']:12s} score {row['score']:.3f} "
              f"px {row['element_contour_px']:5d} R4_el "
              + " ".join(f"{row['R4_el_' + k]:.2f}" for k, _, _ in METHODS)
              + f"  range R4_out {row['range_R4_out']:.3f}{'  *' if row['selected'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
