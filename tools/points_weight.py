"""Weights of the teacher's control points for a weighted L_points (CPU only).

A control point of the teacher's final SVG gets the weight 1 + alpha when it lies within D px
of an element contour, 1 otherwise. The element contours are those of R_elem in the final
evaluation (tools/swiftsketch_final_summary.py, HeldoutReference): the SAM 3 masks of the
elements of the V2 run at n = 16 (meta.json effective_parts without the outline), mapped to
the original frame with the run's reframing (config.npy, checked against the reframing computed
from the npz mask), boundary minus the pixels within 4 px of the object outline, elements with
fewer than 30 contour pixels left out. The SAM 3 cache is the one of the run that made the V2
teacher of the image: the run whose final_svg.svg is the svg_16s of the npz in
outputs/swiftsketch_data/v2_teacher_3000_final (checked against its manifest.json first: v2_teacher
still holds the old teachers of the 162 remade images), looked up in the remake (outputs/teacher_v2/
expand_500_remake), the expansion (expand_500) and the first 1,200 (outputs/teacher_v2/runs).
The ControlSketch teacher of an image uses the same contours (the same image and frame: the
teacher SVGs and the npz mask are 512 x 512 in the original frame). The positions are the final
control points of the teacher (no stroke-to-part assignment of the initialization).

    build LIST NAME       the union of the element contours per image ->
                          OUT/contours_NAME.npz (packed bits, 512 x 512) and OUT/contours_NAME.csv
                          (run, elements, contour pixels)
    stats                 the share of weighted control points (D = 2 / 4 / 8) per class and n for
                          the V2 teacher (v2_3000_final) and the ControlSketch teacher
                          (cs_3000_same_as_v2) -> OUT/stats.csv, OUT/report.md
    figure                a few teachers: input, teacher, the control points (weighted in red)
                          with the contours -> OUT/figure_<teacher>.png

point_weights() is what ncond/train_n_wpoints.py uses in the training.

OUT = outputs/points_weight.
Usage: python tools/points_weight.py build LIST NAME | stats | figure
"""

import csv
import glob
import io
import json
import re
import statistics as st
import sys
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

DATA = REPO / "outputs/swiftsketch_data"
TV2 = REPO / "outputs/teacher_v2"
RUN_ROOTS = (TV2 / "expand_500_remake/runs/T16_s0_adaptive4", TV2 / "expand_500/runs/T16_s0_adaptive4",
             TV2 / "runs/T16_s0")
OUT = REPO / "outputs/points_weight"
V2_FINAL = DATA / "v2_teacher_3000_final"
LISTS = {"v2": (DATA / "lists/v2_3000_final.txt", V2_FINAL),
         "cs": (DATA / "lists/cs_3000_same_as_v2.txt", DATA / "cs_teacher")}
SIZE = 512
SIGMA = 4.0  # the outline band left out, as R_elem
MIN_PX = 30
NS = (16, 24, 32)
DS = (2, 4, 8)
CLASSES = ("bird", "cat", "dog", "elephant", "fish", "lion")


def rows_of(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


def svg_points(svg):
    """(n, 4, 2) control points and the canvas size, as utils.sketch_utils.extract_control_points_from_svg"""
    from svgpathtools import CubicBezier, svg2paths2

    paths, _, attrs = svg2paths2(StringIO(svg))
    pts = [[[s.start.real, s.start.imag], [s.control1.real, s.control1.imag], [s.control2.real, s.control2.imag],
            [s.end.real, s.end.imag]] for p in paths for s in p if isinstance(s, CubicBezier)]
    return np.array(pts, dtype=np.float64).reshape(-1, 4, 2), float(re.sub(r"[^\d.]", "", attrs["width"]))


def find_run(cls, sample):
    """the n = 16 run whose final_svg.svg is the svg_16s of the V2 teacher npz"""
    with np.load(V2_FINAL / cls / f"{sample}.npz", allow_pickle=True) as d:
        svg = str(d["svg_16s"])
    for root in RUN_ROOTS:
        for meta in sorted(glob.glob(str(root / cls / sample / "*" / "meta.json"))):
            run = Path(meta).parent
            if (run / "final_svg.svg").read_text() == svg:
                return run
    raise SystemExit(f"{cls}/{sample}: no V2 run with the svg_16s of the teacher")


def element_contours(cls, sample, mask):
    """({element: contour}, run): R_elem's element contours in the original frame"""
    import swiftsketch_final_summary as fs
    from make_review_c2c3_figure import to_original

    run = find_run(cls, sample)
    meta = json.loads((run / "meta.json").read_text())
    parts = meta["effective_parts"]
    if isinstance(parts, str):
        import ast
        parts = ast.literal_eval(parts)
    names_used = [p["name"] for p in parts if p["name"] != "outline"]
    config = np.load(run / "config.npy", allow_pickle=True).item()
    mine = fs.reframe(mask)
    for k in ("original_center_x", "original_center_y", "scale_w", "scale_h"):
        if (config.get(k) is None) != (k not in mine) or (k in mine and abs(config[k] - mine[k]) > 1e-9):
            raise SystemExit(f"{cls}/{sample} {k}: config {config.get(k)}, computed {mine.get(k)}")
    masks = np.load(run.parents[3] / "_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz")
    names = list(masks["names"])
    fg = mask > 0
    outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
    near_outline = distance_transform_edt(~outline) <= SIGMA
    contours = {}
    for name in names_used:
        if name not in names:
            continue
        m = to_original(masks[f"mask_{names.index(name):04d}"], config)
        edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
        contour = edge & ~near_outline
        if contour.sum() >= MIN_PX:
            contours[name] = contour
    return contours, run


def point_weights(points, dist, d, alpha):
    """points (..., 2) in the 512 frame of the teacher SVG, dist the distance (px) to the nearest
    element contour (inf without contours) -> weights (...): 1 + alpha within d px, else 1"""
    xy = np.floor(np.asarray(points, dtype=np.float64)).astype(int)
    h, w = dist.shape
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    near = np.zeros(xy.shape[:-1], dtype=bool)
    near[inside] = dist[xy[..., 1][inside], xy[..., 0][inside]] <= d
    return np.where(near, 1.0 + alpha, 1.0)


def distance_map(union):
    return distance_transform_edt(~union) if union.any() else np.full(union.shape, np.inf)


def load_contours(name):
    """{"class/file": union of the contours (512 x 512 bool)}"""
    z = np.load(OUT / f"contours_{name}.npz")
    return {k.replace("__", "/"): np.unpackbits(z[k])[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool) for k in z.files}


def _build_one(row):
    cls, f = row
    with np.load(V2_FINAL / cls / f, allow_pickle=True) as d:
        mask = np.asarray(d["mask"], dtype=np.float32)
    contours, run = element_contours(cls, Path(f).stem, mask)
    union = np.zeros((SIZE, SIZE), dtype=bool)
    for c in contours.values():
        union |= c
    return cls, f, np.packbits(union), str(run.relative_to(REPO)), {k: int(v.sum()) for k, v in contours.items()}


def check_manifest(rows):
    """{group: images}: every npz of rows in V2_FINAL against V2_FINAL/manifest.json (sha256 of the file)"""
    import hashlib

    files = json.loads((V2_FINAL / "manifest.json").read_text())["files"]
    groups, bad = {}, []
    for c, f in rows:
        rec = files.get(f"{c}/{f}")
        if rec is None or hashlib.sha256((V2_FINAL / c / f).read_bytes()).hexdigest() != rec["sha256"]:
            bad.append(f"{c}/{f}")
            continue
        groups[rec["group"]] = groups.get(rec["group"], 0) + 1
    if bad:
        raise SystemExit(f"{len(bad)} npz differ from {V2_FINAL / 'manifest.json'}, e.g. {bad[:3]}")
    return groups


def build(list_path, name):
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_of(list_path)
    groups = check_manifest(rows)
    (OUT / f"manifest_check_{name}.json").write_text(json.dumps({"images": len(rows), "matched": sum(groups.values()),
                                                                 "groups": groups}, indent=2))
    print(f"manifest: {sum(groups.values())}/{len(rows)} matched {groups}", flush=True)
    arrays, table = {}, []
    with ProcessPoolExecutor(16) as ex:
        for i, (cls, f, packed, run, sizes) in enumerate(ex.map(_build_one, rows, chunksize=8)):
            arrays[f"{cls}__{f}"] = packed
            table.append({"class": cls, "file": f, "run": run, "elements": len(sizes),
                          "contour_px": sum(sizes.values()), "sizes": json.dumps(sizes)})
            if i % 500 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    np.savez_compressed(OUT / f"contours_{name}.npz", **arrays)
    with (OUT / f"contours_{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"{OUT / f'contours_{name}.npz'}: {len(rows)} images")
    return 0


def _stats_one(args):
    teacher, cls, f, union = args
    root = LISTS[teacher][1]
    dist = distance_map(union)
    out = []
    with np.load(root / cls / f, allow_pickle=True) as d:
        for n in NS:
            pts, size = svg_points(str(d[f"svg_{n}s"]))
            if size != SIZE or pts.shape != (n, 4, 2):
                raise SystemExit(f"{teacher} {cls}/{f} n{n}: canvas {size}, points {pts.shape}")
            for dd in DS:
                wts = point_weights(pts, dist, dd, 1.0)
                out.append({"teacher": teacher, "class": cls, "file": f, "n": n, "d": dd,
                            "weighted": int((wts > 1).sum()), "points": wts.size,
                            "strokes_any": int((wts > 1).any(axis=1).sum())})
    return out


def stats():
    from concurrent.futures import ProcessPoolExecutor

    contours = load_contours("v2_3000_final")
    v2 = {(c, f) for c, f in rows_of(LISTS["v2"][0])}
    cs = {(c, f) for c, f in rows_of(LISTS["cs"][0])}
    if v2 != cs:
        raise SystemExit(f"the two lists differ: {len(v2 - cs)} only in v2, {len(cs - v2)} only in cs")
    jobs = [(t, c, f, contours[f"{c}/{f}"]) for t in ("v2", "cs") for c, f in rows_of(LISTS[t][0])]
    with ProcessPoolExecutor(16) as ex:
        rows = [r for rs in ex.map(_stats_one, jobs, chunksize=16) for r in rs]
    with (OUT / "stats_per_image.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = []
    for t in ("v2", "cs"):
        for dd in DS:
            for n in NS:
                for c in CLASSES + ("全体",):
                    rs = [r for r in rows if r["teacher"] == t and r["d"] == dd and r["n"] == n and c in ("全体", r["class"])]
                    table.append({"teacher": t, "d": dd, "n": n, "class": c, "images": len(rs),
                                  "share": sum(r["weighted"] for r in rs) / sum(r["points"] for r in rs),
                                  "share_strokes": sum(r["strokes_any"] for r in rs) / (len(rs) * n),
                                  "images_none": sum(r["weighted"] == 0 for r in rs)})
    with (OUT / "stats.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    info = list(csv.DictReader((OUT / "contours_v2_3000_final.csv").open()))
    src = {}
    for r in info:
        key = r["run"].split("/runs/")[0].split("/")[-1]
        src[key] = src.get(key, 0) + 1
    md = ["# 重み付き L_points：重みが付く制御点の割合", "",
          "教師の最終の制御点（1 本 4 点）のうち、構成要素の輪郭（R_elem と同じ定義）から d px 以内にあるものの割合。"
          "3,000 枚、512 px の座標。", "",
          f"SAM 3 のキャッシュの出どころ（svg_16s が一致した V2 の回）：{', '.join(f'{k} {v} 枚' for k, v in sorted(src.items()))}。"
          f"要素の数（輪郭が 30 画素以上）：平均 {st.mean(int(r['elements']) for r in info):.2f}、"
          f"0 個の画像 {sum(int(r['elements']) == 0 for r in info)} 枚。", ""]
    names = {"v2": "V2 の教師（(iii)）", "cs": "ControlSketch の教師（(ii)）"}
    for dd in DS:
        md += [f"## d = {dd} px", "", "| クラス | " + " | ".join(f"{names[t].split('（')[0]} n={n}" for t in ("v2", "cs") for n in NS) + " |",
               "|---|" + "---|" * 6]
        for c in CLASSES + ("全体",):
            cells = [next(r for r in table if r["teacher"] == t and r["d"] == dd and r["n"] == n and r["class"] == c)
                     for t in ("v2", "cs") for n in NS]
            md.append(f"| {c} | " + " | ".join(f"{r['share']:.1%}" for r in cells) + " |")
        md += ["", "重みが付く点を 1 つ以上もつ線の割合（全体）：" + "、".join(
            f"{names[t].split('（')[0]} n={n} {next(r for r in table if r['teacher'] == t and r['d'] == dd and r['n'] == n and r['class'] == '全体')['share_strokes']:.1%}"
            for t in ("v2", "cs") for n in NS), ""]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def figure(samples=(("bird", None), ("cat", None), ("dog", None), ("elephant", None), ("fish", None), ("lion", None))):
    """one image per class: the first of the list with at least 3 elements (by the rows of the list)"""
    import cairosvg
    from PIL import Image, ImageDraw, ImageFont

    contours = load_contours("v2_3000_final")
    info = {(r["class"], r["file"]): r for r in csv.DictReader((OUT / "contours_v2_3000_final.csv").open())}
    rows = rows_of(LISTS["v2"][0])
    picks = []
    for cls, _ in samples:
        picks.append(next((c, f) for c, f in rows if c == cls and int(info[(c, f)]["elements"]) >= 3))
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22, index=0)
    cell, pad, head = 300, 8, 44
    d, n = 4, 16
    for teacher in ("v2", "cs"):
        root = LISTS[teacher][1]
        cols = ["入力", f"教師（n = {n}）", f"制御点（赤：{d} px 以内）"]
        img = Image.new("RGB", (pad + 3 * (cell + pad), head + len(picks) * (cell + pad + 28)), "white")
        dr = ImageDraw.Draw(img)
        for j, t in enumerate(cols):
            dr.text((pad + j * (cell + pad), 8), t, fill="black", font=font)
        for i, (cls, f) in enumerate(picks):
            y = head + i * (cell + pad + 28)
            with np.load(root / cls / f, allow_pickle=True) as z:
                svg = str(z[f"svg_{n}s"])
                inp = Image.open(io.BytesIO(z["image"].item())).convert("RGB")  # JPEG bytes
            sk = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=SIZE, output_height=SIZE,
                                                        background_color="white"))).convert("RGB")
            union = contours[f"{cls}/{f}"]
            pts, _ = svg_points(svg)
            wts = point_weights(pts, distance_map(union), d, 1.0)
            ov = Image.blend(sk, Image.new("RGB", sk.size, "white"), 0.6)
            arr = np.asarray(ov).copy()
            arr[union] = (90, 140, 230)
            ov = Image.fromarray(arr)
            od = ImageDraw.Draw(ov)
            for p, wv in zip(pts.reshape(-1, 2), wts.reshape(-1)):
                r = 5
                od.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(220, 30, 30) if wv > 1 else (150, 150, 150))
            for j, im in enumerate((inp.convert("RGB"), sk, ov)):
                img.paste(im.resize((cell, cell)), (pad + j * (cell + pad), y))
            share = (wts > 1).mean()
            dr.text((pad, y + cell + 2), f"{cls}/{Path(f).stem}  要素 {info[(cls, f)]['elements']} 個、重みの付く点 {share:.0%}"
                    "（青：構成要素の輪郭）", fill="black", font=ImageFont.truetype(
                        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18, index=0))
        path = OUT / f"figure_{teacher}.png"
        img.save(path)
        print(path)
    return 0


def main():
    cmd = sys.argv[1:2]
    if cmd == ["build"] and len(sys.argv) == 4:
        return build(sys.argv[2], sys.argv[3])
    if cmd == ["stats"]:
        return stats()
    if cmd == ["figure"]:
        return figure()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
