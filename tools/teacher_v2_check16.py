"""Quality of the n = 16 teacher with the v2 tables against the ControlSketch teacher (no GPU).

For the 1,200 images of outputs/teacher_v2/selection.txt:

    V2   svg_16s of outputs/teacher_v2/data/<class>/<sample>.npz
    CS   svg_16s of the original npz (split.json train_root, only read)

both rendered with cairosvg at 512 px (the SVG frame; the npz image and mask are in
the same frame), and per image

    skel_px     line amount: pixels of the skeleton of the ink (luminance < 0.5), as
                skel_px of the main table
    short       paths whose length (the cubic sampled at 64 points per segment) is
                below SHORT px
    off_mask    paths with at least OFF_SHARE of their sampled points farther than
                OFF_TOL px from the foreground mask (the npz `mask`)

Outliers: images with off_mask >= 2, short >= 1, or skel_px more than 2.5 SD from
the mean of their class and method.

Sheets: per class SHEET_PER_CLASS images (random.Random(f"{SEED}-{class}")), rows of
input / V2 / ControlSketch, outputs/teacher_v2/checks_n16/sheet_<class>.jpg, zipped
into outputs/teacher_v2/checks_n16/sheets_n16.zip.

Writes outputs/teacher_v2/checks_n16/{per_image.csv, outliers.csv, summary.md}.

Usage: python tools/teacher_v2_check16.py
"""

import csv
import io
import json
import random
import statistics as st
import sys
import zipfile
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_main_v2 import paths_of, sample_cubic  # noqa: E402
from teacher_v2 import CLASSES, OUT, SPLIT  # noqa: E402

CHECKS = OUT / "checks_n16"
SIZE = 512
SHORT = 5.0
OFF_TOL = 8.0
OFF_SHARE = 0.5
OUTLIER_SD = 2.5
SHEET_PER_CLASS = 10
SEED = 20261030
METHODS = ("V2", "CS")


def render(svg):
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=SIZE, output_height=SIZE, background_color="white")
    return Image.open(io.BytesIO(png)).convert("RGB")


def measure(svg, far):
    ink = np.asarray(render(svg).convert("L"), dtype=np.float32) / 255 < 0.5
    paths = paths_of_text(svg)
    short = off = 0
    for p in paths:
        pts = sample_cubic(p)
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < SHORT:
            short += 1
        ij = np.clip(np.rint(pts).astype(int), 0, SIZE - 1)
        if far[ij[:, 1], ij[:, 0]].mean() >= OFF_SHARE:
            off += 1
    return {"paths": len(paths), "skel_px": int(skeletonize(ink).sum()) if ink.any() else 0,
            "short": short, "off_mask": off}


def paths_of_text(svg):
    tmp = CHECKS / ".tmp.svg"
    tmp.write_text(svg)
    return paths_of(tmp)


def load(cls, name, train_root):
    new = np.load(OUT / "data" / cls / name, allow_pickle=True)
    old = np.load(train_root / cls / name, allow_pickle=True)
    image = Image.open(io.BytesIO(new["image"].tobytes())).convert("RGB")
    return image, new["mask"] > 0, {"V2": str(new["svg_16s"]), "CS": str(old["svg_16s"])}


def sheet(cls, names, train_root):
    cell, label = 256, 18
    out = Image.new("RGB", (cell * 3, label + (cell + label) * len(names)), "white")
    draw = ImageDraw.Draw(out)
    for j, text in enumerate(("input", "V2 n=16", "ControlSketch n=16")):
        draw.text((j * cell + 4, 3), text, fill=(0, 0, 0))
    for i, name in enumerate(names):
        image, _, svgs = load(cls, name, train_root)
        y = label + i * (cell + label)
        draw.text((4, y + 3), Path(name).stem, fill=(200, 0, 0))
        for j, im in enumerate((image, render(svgs["V2"]), render(svgs["CS"]))):
            im = im.resize((cell, cell), Image.LANCZOS)
            ImageDraw.Draw(im).rectangle([0, 0, cell - 1, cell - 1], outline=(180, 180, 180))
            out.paste(im, (j * cell, y + label))
    path = CHECKS / f"sheet_{cls}.jpg"
    out.save(path, quality=90)
    return path


def main():
    CHECKS.mkdir(parents=True, exist_ok=True)
    train_root = Path(json.loads(SPLIT.read_text(encoding="utf-8"))["train_root"])
    lines = [line.split() for line in (OUT / "selection.txt").read_text().splitlines()]
    rows = []
    for cls, name in lines:
        _, mask, svgs = load(cls, name, train_root)
        far = distance_transform_edt(~mask) > OFF_TOL
        for method in METHODS:
            rows.append({"class": cls, "image": Path(name).stem, "method": method, **measure(svgs[method], far)})
    (CHECKS / ".tmp.svg").unlink(missing_ok=True)

    outliers = []
    for cls in CLASSES:
        for method in METHODS:
            group = [r for r in rows if r["class"] == cls and r["method"] == method]
            mean, sd = st.mean(r["skel_px"] for r in group), st.stdev(r["skel_px"] for r in group)
            for r in group:
                why = []
                if r["off_mask"] >= 2:
                    why.append(f"off_mask {r['off_mask']}")
                if r["short"] >= 1:
                    why.append(f"short {r['short']}")
                if abs(r["skel_px"] - mean) > OUTLIER_SD * sd:
                    why.append(f"skel_px {r['skel_px']} (class mean {mean:.0f}, SD {sd:.0f})")
                if why:
                    outliers.append({**r, "reason": "; ".join(why)})

    def avg(cls, method, key):
        group = [r[key] for r in rows if r["method"] == method and (cls is None or r["class"] == cls)]
        return st.mean(group)

    md = ["# n = 16 の教師：V2 と ControlSketch の教師", "",
          f"1,200 枚（各クラス 200 枚）。線の量 = 骨格の画素数、短い線 = 曲線の長さ {SHORT:g} px 未満、"
          f"マスク外の線 = 点の {OFF_SHARE:.0%} 以上が前景マスク（npz の mask）から {OFF_TOL:g} px より外にある線。", "",
          "| クラス | 線の量 V2 | 線の量 CS | 短い線 V2 | 短い線 CS | マスク外 V2 | マスク外 CS | マスク外のある画像 V2 | CS |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cls in (*CLASSES, None):
        cnt = {m: sum(r["off_mask"] > 0 for r in rows if r["method"] == m and (cls is None or r["class"] == cls))
               for m in METHODS}
        md.append(f"| {cls or '全体'} | {avg(cls, 'V2', 'skel_px'):.0f} | {avg(cls, 'CS', 'skel_px'):.0f} "
                  f"| {avg(cls, 'V2', 'short'):.3f} | {avg(cls, 'CS', 'short'):.3f} "
                  f"| {avg(cls, 'V2', 'off_mask'):.3f} | {avg(cls, 'CS', 'off_mask'):.3f} | {cnt['V2']} | {cnt['CS']} |")
    md += ["", f"外れ値（マスク外の線 2 本以上、短い線 1 本以上、線の量がクラスの平均から {OUTLIER_SD:g} SD 以上）："
           + "、".join(f"{m} {sum(o['method'] == m for o in outliers)} 枚" for m in METHODS) + "（outliers.csv）"]

    sheets = []
    for cls in CLASSES:
        names = sorted(random.Random(f"{SEED}-{cls}").sample([n for c, n in lines if c == cls], SHEET_PER_CLASS))
        sheets.append(sheet(cls, names, train_root))
    with zipfile.ZipFile(CHECKS / "sheets_n16.zip", "w", zipfile.ZIP_STORED) as z:
        for p in sheets:
            z.write(p, p.name)
    md += ["", f"一覧画像：{(CHECKS / 'sheets_n16.zip').relative_to(OUT.parents[1])}"
           f"（{(CHECKS / 'sheets_n16.zip').stat().st_size / 1e6:.1f} MB）"]

    for path, data in ((CHECKS / "per_image.csv", rows), (CHECKS / "outliers.csv", outliers)):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (CHECKS / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
