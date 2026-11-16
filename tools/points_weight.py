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
    stroke_stats          the stroke mode: a curve whose CURVE_SAMPLES points (equally spaced
                          along its arc, ends included) are within D px of a contour for at least
                          frac of them gets 1 + alpha on all its 4 control points; the share of
                          weighted strokes (D 2 / 4 / 8, frac 0.25 / 0.5 / 0.75) per teacher, class
                          and n, and the weights after the normalization per sample (mean 1)
                          -> OUT/stroke_stats.csv, OUT/report_stroke.md
    figure_stroke         as figure, the stroke mode (D 4, frac 0.5), n 16 / 24 / 32
                          -> OUT/figure_stroke_<teacher>.png

weights() (mode point or stroke) is what ncond/train_n_wpoints.py uses in the training.

OUT = outputs/points_weight.
Usage: python tools/points_weight.py build LIST NAME | stats | figure | stroke_stats | figure_stroke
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
CURVE_SAMPLES = 16  # points per curve of the stroke mode
DENSE = 257  # points per curve for its arc length
FRACS = (0.25, 0.5, 0.75)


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


def near_contours(points, dist, d):
    """points (..., 2) in the 512 frame -> (...) bool: the pixel of the point within d px of a
    contour (outside the canvas: no)"""
    xy = np.floor(np.asarray(points, dtype=np.float64)).astype(int)
    h, w = dist.shape
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    near = np.zeros(xy.shape[:-1], dtype=bool)
    near[inside] = dist[xy[..., 1][inside], xy[..., 0][inside]] <= d
    return near


def point_weights(points, dist, d, alpha):
    """points (..., 2) in the 512 frame of the teacher SVG, dist the distance (px) to the nearest
    element contour (inf without contours) -> weights (...): 1 + alpha within d px, else 1"""
    return np.where(near_contours(points, dist, d), 1.0 + alpha, 1.0)


_T = np.linspace(0.0, 1.0, DENSE)[:, None]
_BASIS = np.hstack([(1 - _T) ** 3, 3 * (1 - _T) ** 2 * _T, 3 * (1 - _T) * _T ** 2, _T ** 3])  # (DENSE, 4)


def curve_samples(points, k=CURVE_SAMPLES):
    """(n, 4, 2) cubic Bezier control points -> (n, k, 2): k points equally spaced along the arc
    length of each curve, both ends included (the arc from DENSE points of the curve)"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 4, 2)
    curve = np.einsum("tk,nkd->ntd", _BASIS, pts)  # (n, DENSE, 2)
    cum = np.concatenate([np.zeros((len(pts), 1)), np.cumsum(np.linalg.norm(np.diff(curve, axis=1), axis=2), axis=1)], 1)
    out = np.empty((len(pts), k, 2))
    for i in range(len(pts)):
        total = cum[i, -1]
        if total < 1e-9:  # a point
            out[i] = curve[i, 0]
            continue
        s = np.linspace(0.0, total, k)
        out[i, :, 0] = np.interp(s, cum[i], curve[i, :, 0])
        out[i, :, 1] = np.interp(s, cum[i], curve[i, :, 1])
    return out


def stroke_near(points, dist, d):
    """(n, 4, 2) -> (n,) the share of the CURVE_SAMPLES points of each curve within d px of a contour"""
    return near_contours(curve_samples(points), dist, d).mean(axis=1)


def stroke_weights(points, dist, d, alpha, frac):
    """(n, 4, 2) -> (n, 4): 1 + alpha for all 4 control points of a curve with at least frac of its
    CURVE_SAMPLES points within d px of a contour, else 1"""
    hit = stroke_near(points, dist, d) >= frac - 1e-9
    return np.repeat(np.where(hit, 1.0 + alpha, 1.0)[:, None], 4, axis=1)


def weights(points, dist, d, alpha, mode="stroke", frac=0.5):
    """(n, 4, 2) -> (n, 4): mode point (point_weights) or stroke (stroke_weights)"""
    if mode == "point":
        return point_weights(points, dist, d, alpha)
    if mode == "stroke":
        return stroke_weights(points, dist, d, alpha, frac)
    raise ValueError(mode)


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


# ---------------------------------------------------------------- the stroke mode

def _stroke_stats_one(args):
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
                share = stroke_near(pts, dist, dd)
                row = {"teacher": teacher, "class": cls, "file": f, "n": n, "d": dd, "strokes": n}
                for fr in FRACS:
                    row[f"weighted_f{fr:g}"] = int((share >= fr - 1e-9).sum())
                row["any_point_near"] = int((point_weights(pts, dist, dd, 1.0) > 1).any(axis=1).sum())
                out.append(row)
    return out


def stroke_stats():
    """the share of weighted strokes (stroke mode) per teacher, class, n, d and frac ->
    OUT/stroke_stats_per_image.csv, OUT/stroke_stats.csv, OUT/report_stroke.md"""
    from concurrent.futures import ProcessPoolExecutor

    v2_rows = rows_of(LISTS["v2"][0])
    groups = check_manifest(v2_rows)
    contours = load_contours("v2_3000_final")
    if {(c, f) for c, f in v2_rows} != {(c, f) for c, f in rows_of(LISTS["cs"][0])}:
        raise SystemExit("the two lists differ")
    jobs = [(t, c, f, contours[f"{c}/{f}"]) for t in ("v2", "cs") for c, f in rows_of(LISTS[t][0])]
    with ProcessPoolExecutor(16) as ex:
        rows = [r for rs in ex.map(_stroke_stats_one, jobs, chunksize=16) for r in rs]
    with (OUT / "stroke_stats_per_image.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = []
    for t in ("v2", "cs"):
        for dd in DS:
            for n in NS:
                for c in CLASSES + ("全体",):
                    rs = [r for r in rows if r["teacher"] == t and r["d"] == dd and r["n"] == n and c in ("全体", r["class"])]
                    row = {"teacher": t, "d": dd, "n": n, "class": c, "images": len(rs)}
                    for fr in FRACS:
                        k = f"weighted_f{fr:g}"
                        row[f"share_f{fr:g}"] = sum(r[k] for r in rs) / sum(r["strokes"] for r in rs)
                        row[f"images_none_f{fr:g}"] = sum(r[k] == 0 for r in rs)
                        row[f"images_all_f{fr:g}"] = sum(r[k] == r["strokes"] for r in rs)
                    row["share_any_point"] = sum(r["any_point_near"] for r in rs) / sum(r["strokes"] for r in rs)
                    for a in (1, 3):  # weights normalized per sample (mean 1), d and frac 0.5
                        sh = [r["weighted_f0.5"] / r["strokes"] for r in rs]
                        row[f"mass_a{a}"] = st.mean(x * (1 + a) / (1 + a * x) for x in sh)
                        row[f"w_hit_a{a}"] = st.mean((1 + a) / (1 + a * x) for x in sh if x > 0)
                        row[f"w_other_a{a}"] = st.mean(1 / (1 + a * x) for x in sh if x < 1)
                    table.append(row)
    with (OUT / "stroke_stats.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    def get(t, dd, n, c):
        return next(r for r in table if r["teacher"] == t and r["d"] == dd and r["n"] == n and r["class"] == c)

    names = {"v2": "V2", "cs": "ControlSketch"}
    md = ["# 重み付き L_points（線単位）：重みが付く線の割合", "",
          f"各線（3 次ベジェ）の曲線上に弧長で等間隔に {CURVE_SAMPLES} 点（両端を含む）を取り、そのうち frac 以上が構成要素の輪郭"
          "（R_elem と同じ定義）から d px 以内にある線の割合。その線の制御点 4 つに 1 + α。3,000 枚、512 px の座標。"
          f"V2 の教師は v2_teacher_3000_final（manifest.json と {sum(groups.values())}/{len(v2_rows)} 枚一致："
          + "、".join(f"{k} {v}" for k, v in groups.items()) + "）、ControlSketch の教師は cs_teacher（同じ画像・同じ輪郭）。", "",
          "## d = 4 px、frac = 0.5（学習で使う設定）", "",
          "| クラス | " + " | ".join(f"{names[t]} n={n}" for t in ("v2", "cs") for n in NS) + " |", "|---|" + "---|" * 6]
    for c in CLASSES + ("全体",):
        md.append(f"| {c} | " + " | ".join(f"{get(t, 4, n, c)['share_f0.5']:.1%}" for t in ("v2", "cs") for n in NS) + " |")
    md += ["", "重みの付く線が 0 本の画像（全体、3,000 枚のうち）：" + "、".join(
        f"{names[t]} n={n} {get(t, 4, n, '全体')['images_none_f0.5']}" for t in ("v2", "cs") for n in NS), "",
        "参考：制御点ごとの方式で「重みの付く点を 1 つ以上もつ線」の割合（d = 4）："
        + "、".join(f"{names[t]} n={n} {get(t, 4, n, '全体')['share_any_point']:.1%}" for t in ("v2", "cs") for n in NS), "",
        "## 割り直し（各サンプルで重みの平均を 1）のあとの重み（d = 4、frac = 0.5、画像の平均）", "",
        "| 教師 | n | α | 構成要素の線の重み | ほかの線の重み | L_points のうち構成要素の線の取り分（α = 0 なら線の割合と同じ） |",
        "|---|---|---|---|---|---|"]
    for t in ("v2", "cs"):
        for n in NS:
            r = get(t, 4, n, "全体")
            for a in (1, 3):
                md.append(f"| {names[t]} | {n} | {a} | {r[f'w_hit_a{a}']:.2f} | {r[f'w_other_a{a}']:.2f} | "
                          f"{r['share_f0.5']:.1%} → {r[f'mass_a{a}']:.1%} |")
    md += ["", "## d と frac を変えたとき（全体）", "",
           "| 教師 | d | " + " | ".join(f"frac {fr:g} n={n}" for fr in FRACS for n in NS) + " |", "|---|---|" + "---|" * 9]
    for t in ("v2", "cs"):
        for dd in DS:
            md.append(f"| {names[t]} | {dd} | " + " | ".join(f"{get(t, dd, n, '全体')[f'share_f{fr:g}']:.1%}"
                                                          for fr in FRACS for n in NS) + " |")
    (OUT / "report_stroke.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def figure_stroke():
    """as figure(), the stroke mode (d 4, frac 0.5): weighted strokes in red, the others gray, the
    contours blue, the curve samples as small dots -> OUT/figure_stroke_<teacher>.png"""
    from PIL import Image, ImageDraw, ImageFont

    contours = load_contours("v2_3000_final")
    info = {(r["class"], r["file"]): r for r in csv.DictReader((OUT / "contours_v2_3000_final.csv").open())}
    rows = rows_of(LISTS["v2"][0])
    picks = [next((c, f) for c, f in rows if c == cls and int(info[(c, f)]["elements"]) >= 3) for cls in CLASSES]
    fpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font, small = ImageFont.truetype(fpath, 22, index=0), ImageFont.truetype(fpath, 18, index=0)
    cell, pad, head = 360, 8, 44
    d, frac = 4, 0.5
    for teacher in ("v2", "cs"):
        root = LISTS[teacher][1]
        cols = ["入力"] + [f"n = {n}（赤：重みの付く線）" for n in NS]
        img = Image.new("RGB", (pad + 4 * (cell + pad), head + len(picks) * (cell + pad + 28)), "white")
        dr = ImageDraw.Draw(img)
        for j, t in enumerate(cols):
            dr.text((pad + j * (cell + pad), 8), t, fill="black", font=font)
        for i, (cls, f) in enumerate(picks):
            y = head + i * (cell + pad + 28)
            union = contours[f"{cls}/{f}"]
            dist = distance_map(union)
            with np.load(root / cls / f, allow_pickle=True) as z:
                inp = Image.open(io.BytesIO(z["image"].item())).convert("RGB")  # JPEG bytes
                svgs = {n: str(z[f"svg_{n}s"]) for n in NS}
            img.paste(inp.resize((cell, cell)), (pad, y))
            notes = []
            for j, n in enumerate(NS):
                pts, _ = svg_points(svgs[n])
                hit = stroke_weights(pts, dist, d, 1.0, frac)[:, 0] > 1
                arr = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
                arr[union] = (120, 165, 235)
                ov = Image.fromarray(arr)
                od = ImageDraw.Draw(ov)
                curves = np.einsum("tk,nkd->ntd", _BASIS, pts)
                samples = curve_samples(pts)
                near = near_contours(samples, dist, d)
                for k in np.argsort(hit):  # the weighted strokes on top
                    color = (215, 25, 25) if hit[k] else (110, 110, 110)
                    od.line([tuple(p) for p in curves[k]], fill=color, width=4 if hit[k] else 3, joint="curve")
                    for p, nr in zip(samples[k], near[k]):
                        od.ellipse([p[0] - 2.5, p[1] - 2.5, p[0] + 2.5, p[1] + 2.5],
                                   fill=(255, 140, 0) if nr else (190, 190, 190))
                img.paste(ov.resize((cell, cell), Image.LANCZOS), (pad + (j + 1) * (cell + pad), y))
                notes.append(f"n={n} {int(hit.sum())}/{n} 本")
            dr.text((pad, y + cell + 2), f"{cls}/{Path(f).stem}  要素 {info[(cls, f)]['elements']} 個、重みの付く線 "
                    + "、".join(notes) + "（青：構成要素の輪郭、橙の点：輪郭から 4 px 以内の曲線上の点）", fill="black", font=small)
        path = OUT / f"figure_stroke_{teacher}.png"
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
    if cmd == ["stroke_stats"]:
        return stroke_stats()
    if cmd == ["figure_stroke"]:
        return figure_stroke()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
