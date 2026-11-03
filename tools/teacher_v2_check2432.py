"""Quality of the n = 24 / 32 teacher with the v2 tables against the ControlSketch
teacher, and the lines along the bottom edge for n = 16 / 24 / 32 (no GPU).

The same measures as tools/teacher_v2_check16.py (line amount, paths shorter than
SHORT px, paths off the foreground mask, outliers per class and method) for svg_24s
and svg_32s of outputs/teacher_v2/data (V2) and of the original npz (CS).

Bottom edge, n = 16 / 24 / 32, V2 and CS: images whose foreground mask (npz `mask`)
touches at least BOTTOM_TOUCH of the bottom row, and among them those with a long
horizontal path along the bottom edge: at least BORDER_SHARE of its sampled points
within BORDER px of the bottom edge (as tools/check_main_v2.py) and a horizontal
extent of at least LONG px.

Sheets: per class SHEET_PER_CLASS images (random.Random(f"{SEED}-{class}")), rows of
input / V2 n = 16, 24, 32 / ControlSketch n = 16, 24, 32, zipped into
outputs/teacher_v2/checks_n2432/sheets_n16_24_32.zip.

Writes outputs/teacher_v2/checks_n2432/{per_image.csv, outliers.csv, bottom_edge.csv,
summary.md}.

Usage: python tools/teacher_v2_check2432.py
"""

import csv
import io
import json
import random
import re
import statistics as st
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_main_v2 import NUMBER, sample_cubic  # noqa: E402
from teacher_v2 import CLASSES, OUT, SPLIT  # noqa: E402
from teacher_v2_check16 import OFF_SHARE, OFF_TOL, OUTLIER_SD, SHORT, SIZE, render  # noqa: E402

CHECKS = OUT / "checks_n2432"
NS = (24, 32)
SHEET_NS = (16, 24, 32)
METHODS = ("V2", "CS")
BOTTOM_TOUCH = 0.5
BORDER = 6.0
BORDER_SHARE = 0.8
LONG = 100.0
SHEET_PER_CLASS = 5
SEED = 20261103


def paths(svg):
    out = []
    for d in re.findall(r'<path[^>]* d="([^"]+)"', svg):
        out.append(np.array([float(x) for x in re.findall(NUMBER, d)]).reshape(-1, 2))
    return out


def measure(svg, far):
    ink = np.asarray(render(svg).convert("L"), dtype=np.float32) / 255 < 0.5
    short = off = bottom = 0
    ps = paths(svg)
    for p in ps:
        pts = sample_cubic(p)
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < SHORT:
            short += 1
        ij = np.clip(np.rint(pts).astype(int), 0, SIZE - 1)
        if far[ij[:, 1], ij[:, 0]].mean() >= OFF_SHARE:
            off += 1
        near = pts[:, 1] >= SIZE - BORDER
        if near.mean() >= BORDER_SHARE and np.ptp(pts[near, 0]) >= LONG:
            bottom += 1
    return {"paths": len(ps), "skel_px": int(skeletonize(ink).sum()) if ink.any() else 0,
            "short": short, "off_mask": off, "bottom_lines": bottom}


def load(cls, name, train_root):
    new = np.load(OUT / "data" / cls / name, allow_pickle=True)
    old = np.load(train_root / cls / name, allow_pickle=True)
    image = Image.open(io.BytesIO(new["image"].tobytes())).convert("RGB")
    svgs = {(m, n): str(src[f"svg_{n}s"]) for m, src in (("V2", new), ("CS", old)) for n in SHEET_NS}
    return image, new["mask"] > 0, svgs


def sheet(cls, names, train_root):
    cell, label = 192, 18
    heads = ["input"] + [f"V2 n={n}" for n in SHEET_NS] + [f"CS n={n}" for n in SHEET_NS]
    out = Image.new("RGB", (cell * len(heads), label + (cell + label) * len(names)), "white")
    draw = ImageDraw.Draw(out)
    for j, text in enumerate(heads):
        draw.text((j * cell + 4, 3), text, fill=(0, 0, 0))
    for i, name in enumerate(names):
        image, _, svgs = load(cls, name, train_root)
        y = label + i * (cell + label)
        draw.text((4, y + 3), Path(name).stem, fill=(200, 0, 0))
        ims = [image] + [render(svgs[(m, n)]) for m in METHODS for n in SHEET_NS]
        for j, im in enumerate(ims):
            im = im.resize((cell, cell), Image.LANCZOS)
            ImageDraw.Draw(im).rectangle([0, 0, cell - 1, cell - 1], outline=(180, 180, 180))
            out.paste(im, (j * cell, y + label))
    path = CHECKS / f"sheet_{cls}.jpg"
    out.save(path, quality=90)
    return path


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    CHECKS.mkdir(parents=True, exist_ok=True)
    train_root = Path(json.loads(SPLIT.read_text(encoding="utf-8"))["train_root"])
    lines = [line.split() for line in (OUT / "selection.txt").read_text().splitlines()]
    rows, edge = [], []
    for cls, name in lines:
        _, mask, svgs = load(cls, name, train_root)
        far = distance_transform_edt(~mask) > OFF_TOL
        touch = float(mask[-1].mean())
        for n in SHEET_NS:
            for method in METHODS:
                r = {"class": cls, "image": Path(name).stem, "n": n, "method": method,
                     "mask_bottom_share": round(touch, 3), **measure(svgs[(method, n)], far)}
                rows.append(r)

    def sel(cls=None, n=None, method=None, key=None):
        return [r[key] if key else r for r in rows
                if (cls is None or r["class"] == cls) and (n is None or r["n"] == n)
                and (method is None or r["method"] == method)]

    outliers = []
    for n in NS:
        for cls in CLASSES:
            for method in METHODS:
                group = sel(cls, n, method)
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

    md = ["# n = 24・32 の教師：V2 と ControlSketch の教師", "",
          f"1,200 枚。測り方は checks_n16 と同じです（線の量 = 骨格の画素数、短い線 = 曲線の長さ {SHORT:g} px 未満、"
          f"マスク外の線 = 点の {OFF_SHARE:.0%} 以上が前景マスクから {OFF_TOL:g} px より外にある線）。", ""]
    for n in NS:
        md += [f"## n = {n}", "",
               "| クラス | 線の量 V2 | 線の量 CS | 短い線 V2 | 短い線 CS | マスク外 V2 | マスク外 CS | マスク外のある画像 V2 | CS |",
               "|---|---|---|---|---|---|---|---|---|"]
        for cls in (*CLASSES, None):
            def a(m, k):
                return st.mean(sel(cls, n, m, k))
            cnt = {m: sum(v > 0 for v in sel(cls, n, m, "off_mask")) for m in METHODS}
            md.append(f"| {cls or '全体'} | {a('V2', 'skel_px'):.0f} | {a('CS', 'skel_px'):.0f} "
                      f"| {a('V2', 'short'):.3f} | {a('CS', 'short'):.3f} | {a('V2', 'off_mask'):.3f} "
                      f"| {a('CS', 'off_mask'):.3f} | {cnt['V2']} | {cnt['CS']} |")
        md += ["", "外れ値：" + "、".join(f"{m} {sum(o['n'] == n and o['method'] == m for o in outliers)} 枚"
                                       for m in METHODS), ""]

    md += [f"## 下の縁に沿った横線（前景マスクが下の縁の {BOTTOM_TOUCH:.0%} 以上に接している画像）", "",
           f"横線 = 点の {BORDER_SHARE:.0%} 以上が下の縁から {BORDER:g} px 以内にあり、横幅が {LONG:g} px 以上の線。", "",
           "| n | マスクが接する画像 | そのうち V2 で横線あり | CS で横線あり | 接していない画像で V2 に横線あり |",
           "|---|---|---|---|---|"]
    for n in SHEET_NS:
        v2 = sel(n=n, method="V2")
        cs = {(r["class"], r["image"]): r for r in sel(n=n, method="CS")}
        touching = [r for r in v2 if r["mask_bottom_share"] >= BOTTOM_TOUCH]
        md.append(f"| {n} | {len(touching)} | {sum(r['bottom_lines'] > 0 for r in touching)} "
                  f"| {sum(cs[(r['class'], r['image'])]['bottom_lines'] > 0 for r in touching)} "
                  f"| {sum(r['bottom_lines'] > 0 for r in v2 if r['mask_bottom_share'] < BOTTOM_TOUCH)} |")
        edge += [{"n": n, "class": r["class"], "image": r["image"], "mask_bottom_share": r["mask_bottom_share"],
                  "V2_bottom_lines": r["bottom_lines"], "CS_bottom_lines": cs[(r["class"], r["image"])]["bottom_lines"]}
                 for r in v2]
    md += ["", "クラスごと（n = 16、マスクが接する画像 / そのうち V2 で横線あり）：" + "、".join(
        f"{cls} {sum(1 for r in sel(cls, 16, 'V2') if r['mask_bottom_share'] >= BOTTOM_TOUCH)}"
        f" / {sum(1 for r in sel(cls, 16, 'V2') if r['mask_bottom_share'] >= BOTTOM_TOUCH and r['bottom_lines'] > 0)}"
        for cls in CLASSES)]

    sheets = []
    for cls in CLASSES:
        names = sorted(random.Random(f"{SEED}-{cls}").sample([n for c, n in lines if c == cls], SHEET_PER_CLASS))
        sheets.append(sheet(cls, names, train_root))
    zpath = CHECKS / "sheets_n16_24_32.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in sheets:
            z.write(p, p.name)
    md += ["", f"一覧画像：{zpath.relative_to(OUT.parents[1])}（{zpath.stat().st_size / 1e6:.1f} MB）"]

    write_csv(CHECKS / "per_image.csv", rows)
    write_csv(CHECKS / "outliers.csv", outliers)
    write_csv(CHECKS / "bottom_edge.csv", edge)
    (CHECKS / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
