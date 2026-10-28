"""Checks of the main table with the v2 tables (no GPU), after tools/summarize_main_v2.py.

1. R_elem on the shared elements: per image the elements of the V2 reference
   (summarize_main_v2.Reference: the v2 table, SAM3 masks of outputs/main_v2,
   contour >= MIN_PX) that the D0b run of the same n and seed also used
   (sam_retained_parts of its meta.json); the same recall, V2 and D0b, n = 16 / 24 /
   32, seeds 0-2, V2 - D0b as in the main table (per image the mean over seeds,
   Wilcoxon signed-rank).
2. Near-zero strokes: per final_svg.svg the paths whose start and end are less than
   SHORT px apart (the SVG frame, 512 px), V2 / KMgeoV2 / D0b / ControlSketch, n = 16,
   seed 0; mean per image, images with at least one, and the same with the path
   length (polyline of the cubic sampled at 64 points) below SHORT.
3. Lines along the image border, house_7 / 15 / 27, n = 16, seed 0, V2 / C2 / D0b /
   ControlSketch: paths with at least BORDER_SHARE of their sampled points within
   BORDER px of an image edge, and whether the foreground mask (the outline
   reference, SDXL_samples) touches each edge. outputs/main_v2/checks/house_border.png
   puts the four sketches next to the input.

Writes outputs/main_v2/checks/{shared_elements.csv, short_strokes.csv,
house_border.csv, summary.md, house_border.png}.

Usage: python tools/check_main_v2.py
"""

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_e3_table1_rounding import half_up  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402
from summarize_main_v2 import BASE, NS, ROOT, SAMPLES, SEEDS, SIGMA, Reference, rows_of, sources, wilcoxon_p  # noqa: E402

OUT = BASE / "checks"
SHORT = 5.0
BORDER = 6.0
BORDER_SHARE = 0.8
HOUSES = ("house_7", "house_15", "house_27")
NUMBER = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"


def sketches(method, n, seed):
    """{sample: (class, sketch PNG path)} from the eval inputs."""
    inputs = sources(method, n, seed)[3]
    return {r["sample_id"]: (r["class_name"], Path(r["sketch_image"])) for r in rows_of(inputs)}


def paths_of(svg):
    """Control points (k, 2) of every path of an SVG (M x y C x y x y x y ...)."""
    out = []
    for d in re.findall(r'<path[^>]* d="([^"]+)"', Path(svg).read_text()):
        numbers = [float(x) for x in re.findall(NUMBER, d)]
        out.append(np.array(numbers).reshape(-1, 2))
    return out


def sample_cubic(points, k=64):
    t = np.linspace(0, 1, k)[:, None]
    curves = []
    for i in range(0, len(points) - 3, 3):
        p0, p1, p2, p3 = points[i:i + 4]
        curves.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
    return np.concatenate(curves)


def shared_elements(reference):
    rows, lines = [], []
    runs = {}
    for method in ("V2", "D0b"):
        for n in NS:
            for seed in SEEDS:
                runs[(method, n, seed)] = sketches(method, n, seed)
    for n in NS:
        per_image = {m: {s: {} for s in SEEDS} for m in ("V2", "D0b")}
        counts = []
        for seed in SEEDS:
            for sample, (cls, d0b_png) in runs[("D0b", n, seed)].items():
                meta = json.loads((d0b_png.parent / "meta.json").read_text(encoding="utf-8"))
                d0b_elements = {p["name"] for p in meta["sam_retained_parts"]} - {"outline"}
                outline, contours = reference(cls, sample)
                shared = [k for k in contours if k in d0b_elements]
                counts.append((len(contours), len(shared)))
                for method in ("V2", "D0b"):
                    png = runs[(method, n, seed)][sample][1]
                    ink = load_ink(png, INK_THRESHOLD, True)
                    near = distance_transform_edt(~ink) <= SIGMA
                    value = (st.mean(float((contours[k] & near).sum() / contours[k].sum()) for k in shared)
                             if shared else float("nan"))
                    per_image[method][seed][sample] = value
                    rows.append({"n": n, "seed": seed, "method": method, "image": sample,
                                 "elements_v2": len(contours), "shared": len(shared),
                                 "shared_names": "|".join(shared), "R_elem_shared": value})
        keys = sorted(per_image["V2"][0])
        means = {m: st.mean(st.mean(v for v in per_image[m][s].values() if v == v) for s in SEEDS) for m in per_image}
        diffs = [st.mean(per_image["V2"][s][k] - per_image["D0b"][s][k] for s in SEEDS) for k in keys]
        diffs = [d for d in diffs if d == d]
        p = wilcoxon_p(diffs)
        lines.append(f"| {n} | {st.mean(c[0] for c in counts):.2f} | {st.mean(c[1] for c in counts):.2f} "
                     f"| {half_up(means['V2'], 3)} | {half_up(means['D0b'], 3)} "
                     f"| {'+' if st.mean(diffs) >= 0 else ''}{half_up(st.mean(diffs), 3)}（{p:.2g}、{len(diffs)} 枚） |")
    return rows, lines


def short_strokes():
    rows, lines = [], []
    for method in ("V2", "KMgeoV2", "D0b", "CS"):
        per = []
        for sample, (cls, png) in sketches(method, 16, 0).items():
            paths = paths_of(png.parent / "final_svg.svg")
            chord = [float(np.linalg.norm(p[-1] - p[0])) for p in paths]
            length = [float(np.linalg.norm(np.diff(sample_cubic(p), axis=0), axis=1).sum()) for p in paths]
            row = {"method": method, "image": sample, "paths": len(paths),
                   "chord_lt5": sum(c < SHORT for c in chord), "length_lt5": sum(x < SHORT for x in length)}
            rows.append(row)
            per.append(row)
        label = {"CS": "ControlSketch", "KMgeoV2": "＋幾何"}.get(method, method)
        lines.append(f"| {label} | {st.mean(r['chord_lt5'] for r in per):.2f} | {sum(r['chord_lt5'] > 0 for r in per)} "
                     f"| {st.mean(r['length_lt5'] for r in per):.2f} | {sum(r['length_lt5'] > 0 for r in per)} "
                     f"| {st.mean(r['paths'] for r in per):.1f} |")
    return rows, lines


def house_border():
    rows, lines, columns = [], [], []
    methods = ("V2", "C2", "D0b", "CS")
    for sample in HOUSES:
        fg = np.load(SAMPLES / "house" / f"{sample}.npz", allow_pickle=True)["mask"] > 0
        h, w = fg.shape
        touch = {"top": int(fg[0].sum()), "bottom": int(fg[-1].sum()), "left": int(fg[:, 0].sum()),
                 "right": int(fg[:, -1].sum())}
        cells, images = [], []
        for method in methods:
            png = sketches(method, 16, 0)[sample][1]
            images.append(png)
            border = []
            for p in paths_of(png.parent / "final_svg.svg"):
                pts = sample_cubic(p)
                near = {"top": pts[:, 1] <= BORDER, "bottom": pts[:, 1] >= h - BORDER,
                        "left": pts[:, 0] <= BORDER, "right": pts[:, 0] >= w - BORDER}
                for edge, mask in near.items():
                    if mask.mean() >= BORDER_SHARE:
                        border.append(edge)
            rows.append({"image": sample, "method": method, "border_paths": len(border),
                         "edges": "|".join(border), **{f"mask_{k}_px": v for k, v in touch.items()}})
            cells.append(f"{len(border)}" + (f"（{'・'.join(sorted(set(border)))}）" if border else ""))
        mask_text = "・".join(f"{k} {v}" for k, v in touch.items() if v) or "接していない"
        lines.append(f"| {sample} | " + " | ".join(cells) + f" | {mask_text} |")
        columns.append([images[0].parent / "input.png", *images])
    size = 256
    sheet = Image.new("RGB", (size * 5, (size + 16) * len(columns) + 16), "white")
    draw = ImageDraw.Draw(sheet)
    for j, label in enumerate(("input", "V2", "C2", "D0b", "ControlSketch")):
        draw.text((j * size + 4, 2), label, fill=(0, 0, 0))
    for i, (sample, paths) in enumerate(zip(HOUSES, columns)):
        y = 16 + i * (size + 16)
        draw.text((4, y + 2), sample, fill=(200, 0, 0))
        for j, p in enumerate(paths):
            im = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
            ImageDraw.Draw(im).rectangle([0, 0, size - 1, size - 1], outline=(180, 180, 180))
            sheet.paste(im, (j * size, y + 16))
    sheet.save(OUT / "house_border.png")
    return rows, lines


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shared_rows, shared_lines = shared_elements(Reference())
    short_rows, short_lines = short_strokes()
    border_rows, border_lines = house_border()
    md = ["# 主表の確認（GPU なし）", "",
          "## 構成要素の再現率：v2 の表と D0b の要素の共通部分", "",
          "| n | 要素数（v2） | 共通 | V2 | D0b | V2 − D0b（p、画像数） |", "|---|---|---|---|---|---|",
          *shared_lines, "",
          f"## 長さがほぼ 0 の線（n=16・乱数 0、1 枚あたり、{SHORT:g} px 未満）", "",
          "| 手法 | 始点−終点 < 5 px | その線がある画像 | 曲線の長さ < 5 px | その線がある画像 | 線の数 |",
          "|---|---|---|---|---|---|", *short_lines, "",
          f"## house の画像の縁に沿った線（n=16・乱数 0、縁から {BORDER:g} px 以内に点の {BORDER_SHARE:.0%} 以上がある線の本数）", "",
          "| 画像 | V2 | C2 | D0b | ControlSketch | 前景マスクが縁に接する画素 |", "|---|---|---|---|---|---|",
          *border_lines, "", f"画像：{(OUT / 'house_border.png').relative_to(ROOT)}"]
    write_csv(OUT / "shared_elements.csv", shared_rows)
    write_csv(OUT / "short_strokes.csv", short_rows)
    write_csv(OUT / "house_border.csv", border_rows)
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
