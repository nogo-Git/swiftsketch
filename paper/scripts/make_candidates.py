"""Step 2 of the teaser: F4 table, per-n difference distribution, candidates.

Outputs under paper/fig/candidates/:
    f4_table.csv               one row per image and n: F4 k-means, D0b, diff
    f4_diff_distribution.csv   per n: mean, min, Q1, median, Q3, max of diff
    candidates.csv             the shortlisted images and why
    contact_<image_id>.png     input + 2x3 sketches, F4 under each cell

F4 is read from the evaluation CSVs (teaser_common.F4_SOURCES), never
recomputed. diff = F4(D0b) - F4(k-means).

Selection, fixed before looking at the sheets:
  1. eligible: diff at n=16 >= the n=16 median, and not above the Tukey fence
     Q3 + 1.5 IQR (so no outlier stands in for the typical result);
  2. one image per class; within a class prefer diff > 0 at all three n, then
     the diff at n=16 closest to the median of the eligible set;
  3. bicycle is always included; if no bicycle is eligible the best-ranked
     bicycle is taken and flagged. Every other eligible bicycle is added as an
     extra so the saddle can be checked on more than one image.
"""

import argparse
import csv
from pathlib import Path
import statistics as st
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teaser_common as tc  # noqa: E402

DEFAULT_OUTPUT = tc.ROOT / "paper/fig/candidates"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CELL = 256
GAP = 8
LABEL_W = 150
HEADER_H = 40
SCORE_H = 30
ROW_LABELS = {"kmeans": "ControlSketch", "d0b": "提案手法"}


def quartiles(values):
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return float(q1), float(q2), float(q3)


def build_table(f4):
    rows = []
    for image_id in tc.image_ids():
        for n in (16, 24, 32):
            k = f4[("kmeans", n)][image_id]
            d = f4[("d0b", n)][image_id]
            rows.append({"image_id": image_id, "class_name": tc.class_of(image_id),
                         "n": n, "f4_kmeans": k, "f4_d0b": d, "diff": d - k})
    return rows


def distribution(rows):
    out = []
    for n in (16, 24, 32):
        diffs = [r["diff"] for r in rows if r["n"] == n]
        q1, q2, q3 = quartiles(diffs)
        out.append({"n": n, "count": len(diffs), "mean": st.mean(diffs),
                    "min": min(diffs), "q1": q1, "median": q2, "q3": q3,
                    "max": max(diffs),
                    "n_positive": sum(d > 0 for d in diffs)})
    return out


def select(rows, dist):
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image_id"], {})[r["n"]] = r["diff"]
    d16 = next(d for d in dist if d["n"] == 16)
    fence = d16["q3"] + 1.5 * (d16["q3"] - d16["q1"])
    eligible = {i: v for i, v in by_image.items()
                if d16["median"] <= v[16] <= fence}
    target = st.median(v[16] for v in eligible.values())

    def rank(item):
        image_id, v = item
        consistent = all(v[n] > 0 for n in (16, 24, 32))
        return (not consistent, abs(v[16] - target))

    chosen = []
    classes = sorted({tc.class_of(i) for i in by_image})
    for cls in classes:
        pool = sorted(((i, v) for i, v in eligible.items()
                       if tc.class_of(i) == cls), key=rank)
        note = "eligible"
        if not pool and cls == "bicycle":
            pool = sorted(((i, v) for i, v in by_image.items()
                           if tc.class_of(i) == cls),
                          key=lambda item: -item[1][16])
            note = "forced: no bicycle is eligible"
        if not pool:
            continue
        chosen.append((pool[0][0], cls, "primary", note))
        if cls == "bicycle":
            chosen.extend((i, cls, "bicycle_extra", "eligible")
                          for i, _ in pool[1:] if note == "eligible")

    out = []
    for image_id, cls, role, note in chosen:
        v = by_image[image_id]
        out.append({"image_id": image_id, "class_name": cls, "role": role,
                    "note": note, "diff_n16": v[16], "diff_n24": v[24],
                    "diff_n32": v[32],
                    "all_positive": all(v[n] > 0 for n in (16, 24, 32)),
                    "abs_dev_from_target": abs(v[16] - target)})
    return out, {"n16_median": d16["median"], "n16_fence": fence,
                 "target": target, "n_eligible": len(eligible)}


def centered(draw, box, text, font):
    left, top, right, bottom = box
    tl, tt, tr, tb = draw.textbbox((0, 0), text, font=font)
    draw.text((left + (right - left - (tr - tl)) / 2 - tl,
               top + (bottom - top - (tb - tt)) / 2 - tt),
              text, fill=(0, 0, 0), font=font)


def contact_sheet(image_id, f4, crop):
    font = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 18)
    left, top, side, _ = crop
    box = (left, top, left + side, top + side)
    width = LABEL_W + (CELL + GAP) * 4 + GAP
    row_h = CELL + SCORE_H
    height = HEADER_H + row_h * 2 + GAP * 3 + 34
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    def x_of(col):
        return LABEL_W + GAP + col * (CELL + GAP)

    centered(draw, (x_of(0), 0, x_of(0) + CELL, HEADER_H), "入力", font)
    for col, n in enumerate(tc.STROKE_COUNTS, start=1):
        centered(draw, (x_of(col), 0, x_of(col) + CELL, HEADER_H),
                 f"n = {n}", font)

    source = Image.open(tc.input_png(image_id)).convert("RGB")
    source = source.crop(box).resize((CELL, CELL), Image.LANCZOS)
    y0 = HEADER_H
    sheet.paste(source, (x_of(0), y0))
    for row, condition in enumerate(tc.CONDITIONS):
        y = HEADER_H + row * (row_h + GAP)
        centered(draw, (0, y, LABEL_W, y + CELL), ROW_LABELS[condition], font)
        for col, n in enumerate(tc.STROKE_COUNTS, start=1):
            # Rendered at 2x then cropped so the thumbnail stays sharp; the
            # crop box is the same for all six cells.
            image = tc.render_svg(tc.sketch_svg(condition, image_id, n), 2.0)
            image = image.crop(tuple(2 * c for c in box)).resize(
                (CELL, CELL), Image.LANCZOS)
            sheet.paste(image, (x_of(col), y))
            draw.rectangle([x_of(col) - 1, y - 1, x_of(col) + CELL,
                            y + CELL], outline=(200, 200, 200))
            centered(draw, (x_of(col), y + CELL, x_of(col) + CELL,
                            y + CELL + SCORE_H),
                     f"F4 = {f4[(condition, n)][image_id]:.3f}", small)
    draw.text((GAP, height - 30),
              f"{image_id}   crop x={left} y={top} side={side} (512² canvas, "
              f"stroke width as in SVG)", fill=(90, 90, 90), font=small)
    return sheet


def write_csv(path, rows, float_digits=6):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, float_digits)
                                 if isinstance(v, float) else v)
                             for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    f4 = tc.load_f4()
    for key, values in f4.items():
        if set(values) != set(tc.image_ids()):
            raise ValueError(f"F4 for {key} does not cover the 50 images")
    rows = build_table(f4)
    dist = distribution(rows)
    candidates, info = select(rows, dist)

    write_csv(out / "f4_table.csv", rows)
    write_csv(out / "f4_diff_distribution.csv", dist)
    write_csv(out / "candidates.csv", candidates)
    for c in candidates:
        crop = tc.common_crop(c["image_id"])
        contact_sheet(c["image_id"], f4, crop).save(
            out / f"contact_{c['image_id']}.png")

    for d in dist:
        print("n={n}: mean {mean:+.4f}  Q1 {q1:+.4f}  median {median:+.4f}  "
              "Q3 {q3:+.4f}  min {min:+.4f}  max {max:+.4f}  "
              "positive {n_positive}/{count}".format(**d))
    print("selection:", {k: round(v, 4) if isinstance(v, float) else v
                         for k, v in info.items()})
    for c in candidates:
        print("{image_id:12s} {role:13s} d16 {diff_n16:+.4f} d24 {diff_n24:+.4f}"
              " d32 {diff_n32:+.4f} all+ {all_positive} {note}".format(**c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
