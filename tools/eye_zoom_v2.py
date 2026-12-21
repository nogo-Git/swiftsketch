"""eye_zoom, two checks without generating again (CPU; the user's request of 12/21). The inverse warp of the control
points alone loses accuracy (the teacher's round trip: eyes -0.13 at x2), so whether the eye recall rose is unknown.

1. wspace: score in the warped space. The students: the sketches generated from the warped image before the inverse
   warp (eye_zoom's sketches/<cond>/warped, w5 PNG at 512). The references: the object mask and the SAM 3 element
   masks warped forward (nearest), the outline and the element contours taken again there (as
   train_refine_stages.Reference: mask boundary minus the pixels within 4 px of the outline, >= 30 px). The teacher V2:
   its w5 raster (train_refine_stages' teacher_V2 n<N>_s0_w5.png) warped as an image (bilinear), then inked as
   measure_edge_prf.load_ink (threshold, skeleton). Recall at 4, 8, 12 px; R_elem, R_out at 4 px (as
   swiftsketch_final_summary.part_recall). Eye strokes counted with the warped masks (teacher_stroke_spread's
   assignment; the teacher's sample points warped forward point by point). Conditions x1 (must equal the original
   space), eye2, eye3, ctl2, ctl3; no refinement.
2. A finer inverse warp: each stroke sampled at M points, every point moved back, a cubic fit by least squares (the
   parameters improved by ITERS steps of projecting the points on the curve). The teacher's round trip as in
   eye_zoom.roundtrip (warp the curve, fit a cubic: the "generated" stroke), moved back by the new method ->
   OUT/roundtrip_new. If it is closer, the generations are moved back again with it (reinv: raw, and F1's refinement
   with the original image's stored features) and scored in the original space (score).

    wspace          OUT/wspace/<class>/<stem>.json (per image; resumable)
    roundtrip       OUT/roundtrip_new/<cond>/<class>/<stem>/n<N>.svg, _w5.png
    reinv           OUT/sketches/<cond>/<raw|F1>/<class>/<stem>/n<N>.svg, .png, _w5.png
    score           OUT/scores.csv, OUT/roundtrip_scores.csv, OUT/wspace.csv
    report          OUT/table.csv, OUT/report_tables.md
OUT = outputs/swiftsketch_eval/eye_zoom_v2. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (wspace, score: pools of 8).
"""

import csv
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_zoom as ez  # noqa: E402
import train_refine_stages as trs  # noqa: E402

OUT = trs.EV / "eye_zoom_v2"
EZ = ez.OUT
NS = (16, 24, 32)
TOLS = (4, 8, 12)
SIGMA = 4.0
MIN_PX = 30
M = 64
ITERS = 0  # the projection step of fit_cubic_iter diverged in a check (12/21: x2 mean 8.9 px, max 685 px); plain least squares 0.6 px
WORKERS = int(os.environ.get("EZ2_WORKERS", "8"))


# ---------------------------------------------------------------- geometry (no file access; tested)

def bezier_d(ctrl, t):
    """first and second derivatives of a cubic (4, 2) at t (m,)"""
    t = np.asarray(t)[:, None]
    p0, p1, p2, p3 = ctrl
    d1 = 3 * (1 - t) ** 2 * (p1 - p0) + 6 * (1 - t) * t * (p2 - p1) + 3 * t ** 2 * (p3 - p2)
    d2 = 6 * (1 - t) * (p2 - 2 * p1 + p0) + 6 * t * (p3 - 2 * p2 + p1)
    return d1, d2


def fit_cubic_iter(points, t0, iters=ITERS):
    """least squares cubic of points, then iters rounds of: move each inner t to the curve's nearest point (one Newton
    step), fit again. The end parameters stay 0 and 1."""
    t = np.asarray(t0, dtype=np.float64).copy()
    ctrl = ez.fit_cubic(points, t)
    for _ in range(iters):
        b = ez.bernstein(t) @ ctrl
        d1, d2 = bezier_d(ctrl, t)
        r = b - points
        num = (r * d1).sum(1)
        den = (d1 * d1).sum(1) + (r * d2).sum(1)
        step = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1), 0)
        t2 = np.clip(t - step, 0, 1)
        t2[0], t2[-1] = 0.0, 1.0
        t = np.maximum.accumulate(t2)
        ctrl = ez.fit_cubic(points, t)
    return ctrl


def inverse_dense(ctrl, warp, m=M, iters=ITERS):
    """a stroke (4, 2) of the warped frame moved back: m points on it, each moved back, a cubic fit to them"""
    t = np.linspace(0, 1, m)
    return fit_cubic_iter(warp.inverse(ez.bernstein(t) @ ctrl), t, iters)


def forward_fit(ctrl, warp, m=M):
    """the "generated" stroke of eye_zoom.roundtrip: m points of the curve warped forward, a cubic fit (same t)"""
    t = np.linspace(0, 1, m)
    return ez.fit_cubic(warp.forward(ez.bernstein(t) @ ctrl), t)


def recalls(outline, contours, ink, tols=TOLS):
    """{tol: {"R_out": .., "R_elem": .., name: recall}} given the ink (bool) and the reference"""
    from scipy.ndimage import distance_transform_edt

    dist = distance_transform_edt(~ink)
    out = {}
    for t in tols:
        near = dist <= t
        row = {"R_out": float((outline & near).sum() / outline.sum())}
        for name, c in contours.items():
            row[name] = float((c & near).sum() / c.sum())
        row["R_elem"] = float(np.mean([row[k] for k in contours])) if contours else float("nan")
        out[t] = row
    return out


def reference_from(obj, elements):
    """outline, {name: contour}, and the masks of teacher_stroke_spread (dilated, areas, edges) of given masks"""
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

    outline = obj & ~binary_erosion(obj, np.ones((3, 3), dtype=bool))
    near_outline = distance_transform_edt(~outline) <= SIGMA
    disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= SIGMA
    contours, dilated, areas, edges, full = {}, {}, {}, {}, {}
    for name, m in elements.items():
        if not m.any():
            continue
        edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
        full[name], dilated[name], areas[name], edges[name] = m, binary_dilation(m, disk), float(m.sum()), edge
        c = edge & ~near_outline
        if c.sum() >= MIN_PX:
            contours[name] = c
    return {"shape": obj.shape, "scale": float(np.sqrt(obj.sum())), "outline": outline, "contours": contours,
            "full": full, "dilated": dilated, "areas": areas, "edges": edges}


def eye_names(names):
    return [k for k in names if k in ("eyes", "eye")]


def count_eyes(stroke_points, ref):
    """the strokes assigned to the eye element(s) (teacher_stroke_spread's assignment); None if no eye contour"""
    import teacher_stroke_spread as tss

    names = eye_names(ref["contours"])
    if not names:
        return None
    k = 0
    for pts in stroke_points:
        lab, _ = tss.assign_stroke(tss.label_points(pts, ref["dilated"], ref["areas"], ref["shape"]), ref["areas"])
        k += lab in names
    return k


def ink_of(gray, threshold):
    from skimage.morphology import skeletonize

    ink = gray.astype(np.float32) / 255.0 < threshold
    return skeletonize(ink) if ink.any() else ink


# ---------------------------------------------------------------- 1. warped space

def wspace_job(job):
    import tolerance_strokes as ts
    import teacher_stroke_spread as tss
    from measure_edge_prf import INK_THRESHOLD
    from PIL import Image

    c, stem = job
    path = OUT / "wspace" / c / f"{stem}.json"
    if path.exists():
        return 0
    info = json.loads((EZ / "warps" / c / f"{stem}.json").read_text())
    obj = trs.npz_mask("heldout", c, stem) > 0
    masks = ts.SetMasks("heldout")(c, stem)
    orig_outline, orig_contours = ts.reference("heldout")(c, stem)
    rows = []
    for cond in ez.CONDS:
        w = ez.warp_of(info, cond)
        wobj = ez.warp_image(obj.astype(np.uint8), w, order=0, fill=0) > 0
        wel = {k: ez.warp_image(m.astype(np.uint8), w, order=0, fill=0) > 0 for k, m in masks["full"].items()}
        ref = reference_from(wobj, wel)
        if cond == "x1":
            same = np.array_equal(ref["outline"], orig_outline) and set(ref["contours"]) == set(orig_contours) and \
                all(np.array_equal(ref["contours"][k], orig_contours[k]) for k in orig_contours)
            if not same:
                raise SystemExit(f"{stem}: x1 reference differs from the original")
        for n in NS:
            tdir = trs.gen_dir("heldout", "teacher_V2") / c / stem
            tgray = np.asarray(Image.open(tdir / f"n{n}_s{trs.SEED}_w5.png").convert("L"))
            tink = ink_of(ez.warp_image(tgray, w, order=1, fill=255), INK_THRESHOLD)
            sdir = EZ / "sketches" / cond / "warped" / c / stem
            sink = ink_of(np.asarray(Image.open(sdir / f"n{n}_w5.png").convert("L")), INK_THRESHOLD)
            tsegs = tss.parse_paths((tdir / f"n{n}_s{trs.SEED}.svg").read_text())
            tpts = [w.forward(tss.sample_path(s)) for s in tsegs]
            ssegs = tss.parse_paths(ts.svg_512((sdir / f"n{n}.svg").read_text()))
            spts = [tss.sample_path(s) for s in ssegs]
            for who, ink, pts in (("teacher", tink, tpts), ("student", sink, spts)):
                rec = recalls(ref["outline"], ref["contours"], ink)
                row = {"class": c, "sample": stem, "cond": cond, "n": n, "who": who, "k_eyes": count_eyes(pts, ref)}
                for t in TOLS:
                    eyes = [rec[t][k] for k in eye_names(ref["contours"])]
                    row[f"eyes_{t}"] = float(np.mean(eyes)) if eyes else None
                row["R_elem"] = rec[4]["R_elem"]
                row["R_out"] = rec[4]["R_out"]
                rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print("wspace", c, stem, flush=True)
    return 1


def wspace():
    ez.host_ok()
    jobs = [(c, Path(f).stem) for c, f in trs.items("heldout")]
    with Pool(WORKERS) as pool:
        done = sum(pool.imap_unordered(wspace_job, jobs))
    print(f"wspace: {done} new images", flush=True)
    return 0


# ---------------------------------------------------------------- 2. the finer inverse

def path_d(new):
    return f"M {new[0][0]} {new[0][1]}" + "".join(
        f" C {a[0]} {a[1]} {b[0]} {b[1]} {e[0]} {e[1]}" for a, b, e in zip(new[1::3], new[2::3], new[3::3]))


def roundtrip_job(job):
    import cairosvg

    c, stem = job
    info = json.loads((EZ / "warps" / c / f"{stem}.json").read_text())
    for n in NS:
        src = trs.gen_dir("heldout", "teacher_V2") / c / stem / f"n{n}_s{trs.SEED}.svg"
        text = src.read_text()
        for cond in [k for k in ez.CONDS if k != "x1"]:
            png = OUT / "roundtrip_new" / cond / c / stem / f"n{n}_w5.png"
            if png.exists():
                continue
            w = ez.warp_of(info, cond)

            def sub(mt):
                pts = ez.parse_d(mt.group(2))
                new = []
                for i in range(0, len(pts) - 1, 3):
                    seg = inverse_dense(forward_fit(pts[i:i + 4], w), w)
                    new += list(seg) if not new else list(seg[1:])
                return mt.group(1) + path_d(np.array(new)) + '"'

            out = re.sub(r'(<path[^>]*\sd=")([^"]+)"', sub, text)
            png.parent.mkdir(parents=True, exist_ok=True)
            png.with_name(f"n{n}.svg").write_text(out)
            png.write_bytes(cairosvg.svg2png(bytestring=out.encode(), output_width=512, output_height=512,
                                             background_color="white"))
    return 1


def roundtrip():
    ez.host_ok()
    jobs = [(c, Path(f).stem) for c, f in trs.items("heldout")]
    with Pool(WORKERS) as pool:
        list(pool.imap_unordered(roundtrip_job, jobs))
    return 0


def reinv():
    """the eye_zoom generations (warped frame) moved back with inverse_dense; raw and F1"""
    import torch

    ez.host_ok()
    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import teacher_stroke_spread as tss
    import utils.sketch_utils as su
    from ncond.generate_n import load, write_sketch
    from swiftsketch_final_eval import redraw

    args, refine = load(str(trs.EXTRA_REFINE["iii500"][1]))
    spec = json.loads(trs.DIFFUSIONS["iii500"].read_text())
    dargs = json.loads((Path(spec["diffusion"]).parent / "args.json").read_text())
    assert (dargs["scaling_factor"], dargs["canvas_width"]) == (args.scaling_factor, args.canvas_width)
    rows = trs.items("heldout")
    for cond in [k for k in ez.CONDS if k != "x1"]:
        for c, f in rows:
            stem = Path(f).stem
            info = json.loads((EZ / "warps" / c / f"{stem}.json").read_text())
            w = ez.warp_of(info, cond)
            feats = torch.as_tensor(su.load_entry(str(trs.data_root("heldout") / c / f))[ez.FEATURES_KEY])[None]
            for n in NS:
                outs = {k: OUT / "sketches" / cond / k / c / stem / f"n{n}.svg" for k in ez.KINDS}
                if all(p.with_name(f"n{n}_w5.png").exists() for p in outs.values()):
                    continue
                segs = tss.parse_paths((EZ / "sketches" / cond / "warped" / c / stem / f"n{n}.svg").read_text())
                if len(segs) != n or any(len(s) != 1 for s in segs):
                    raise SystemExit(f"{cond} {stem} n{n}: not n single cubics")
                scale = ez.CANVAS / ez.INPUT
                back = np.stack([inverse_dense(s[0] * scale, w) / scale for s in segs])  # (n, 4, 2) at 224
                x = ez.to_norm(torch.from_numpy(back).float()[None], args)
                with torch.no_grad():
                    pts = {"raw": x, "F1": refine(x=x, timesteps=torch.zeros(1, dtype=torch.long), image_features=feats)}
                for k, p in pts.items():
                    write_sketch(p[0], args, outs[k])
                    redraw(OUT / "sketches" / cond / k, [(c, f)], f"n{n}")
            print("reinv", cond, stem, flush=True)
    return 0


# ---------------------------------------------------------------- score

def score():
    import data_scale as ds

    ez.host_ok()
    os.chdir(trs.REPO)
    # warped space
    wrows = []
    for c, f in trs.items("heldout"):
        wrows += json.loads((OUT / "wspace" / c / f"{Path(f).stem}.json").read_text())
    ds.write_rows(OUT / "wspace.csv", wrows)
    # original space: the new inverse
    keys = [(cond, kind, OUT / "sketches" / cond / kind) for cond in ez.CONDS if cond != "x1" for kind in ez.KINDS]
    jobs = []
    for cond, kind, d in keys:
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                jobs.append(((cond, kind), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"), str(d / c / s / f"n{n}.svg"))))
    rt_jobs = []
    for cond in [k for k in ez.CONDS if k != "x1"]:
        d = OUT / "roundtrip_new" / cond
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                rt_jobs.append(((cond, "teacher"), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"), str(d / c / s / f"n{n}.svg"))))
    with Pool(WORKERS) as pool:
        rows = list(pool.imap(ez.measure_job, jobs, chunksize=8))
        rt = list(pool.imap(ez.measure_job, rt_jobs, chunksize=8))
    f4s = {}
    for r in rows:
        key = (r["cond"], r["kind"], int(r["n"]))
        if key not in f4s:
            f4s[key] = ez.f4(next(x[2] for x in keys if x[0] == r["cond"] and x[1] == r["kind"]), r["n"])
        r["F4"] = f4s[key].get(r["sample"], "")
    ds.write_rows(OUT / "scores.csv", rows)
    for r in rt:
        r["F4"] = ""
    ds.write_rows(OUT / "roundtrip_scores.csv", rt)
    print(f"{len(wrows)} + {len(rows)} + {len(rt)} rows", flush=True)
    return 0


# ---------------------------------------------------------------- report

NAMES = {"x1": "×1", "eye2": "目 ×2", "eye3": "目 ×3", "ctl2": "対照 ×2", "ctl3": "対照 ×3"}
SCALED = {"x1": 4, "eye2": 8, "eye3": 12, "ctl2": 4, "ctl3": 4}


def ratio(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None and not np.isnan(a) and not np.isnan(b)]
    return float(np.mean([a for a, _ in pairs]) / np.mean([b for _, b in pairs])) if pairs else float("nan")


def report():
    import data_scale as ds

    infos = {Path(p).stem: json.loads(Path(p).read_text()) for p in (EZ / "warps").glob("*/*.json")}
    with_eyes = {s for s, i in infos.items() if i["eye"]}
    w = [r for r in csv.DictReader((OUT / "wspace.csv").open(newline="")) if r["sample"] in with_eyes]
    num = lambda v: None if v in ("", "None") else float(v)  # noqa: E731
    by = {}
    for r in w:
        by.setdefault((r["cond"], r["sample"], r["n"]), {})[r["who"]] = r
    # x1 against the original space (eye_zoom's x1 rows)
    old = {(r["sample"], r["n"]): r for r in csv.DictReader((EZ / "scores.csv").open(newline=""))
           if r["cond"] == "x1" and r["kind"] == "raw"}
    worst = 0.0
    for (cond, s, n), d in by.items():
        if cond == "x1" and (s, n) in old:
            for a, b in (("R_elem", "R_elem_4"), ("R_out", "R_out"), ("eyes_4", "eyes")):
                if num(d["student"][a]) is not None and old[(s, n)][b] not in ("", "nan"):
                    worst = max(worst, abs(num(d["student"][a]) - float(old[(s, n)][b])))
    table = []
    md = ["# eye_zoom の続き：変形した空間での採点と、密な点での逆変換", "",
          "tools/eye_zoom_v2.py。eye_zoom の生成をそのまま使う（生成し直していない）。opt120 の目がある "
          f"{len(with_eyes)} 枚、n = 16・24・32 をまとめた値、CPU（npalgpu05）。保持率・本数比は同じ空間の教師 V2 に対する値。", "",
          "## 1. 変形した空間で採点（精製なし）", "",
          f"×1 は元の空間の採点と一致（R_elem・R_out・eyes の画像ごとの差の最大 {worst:.1e}、参照の輪郭も一致）。"
          "教師は w5 のラスタを画像ごと順変換。「eyes（4·s px）」は許容距離を拡大率に合わせた値（目 ×2 は 8 px、×3 は 12 px。"
          "×1・対照は 4 px のまま）。", "",
          "| 条件 | 目の本数比 | 目 ≥ 1 | eyes 4 px | eyes 4·s px | R_elem | R_out |", "|---|---|---|---|---|---|---|"]
    for cond in ez.CONDS:
        ds_ = [d for (cc, s, n), d in by.items() if cc == cond and "student" in d and "teacher" in d]
        tk = [(num(d["student"]["k_eyes"]), num(d["teacher"]["k_eyes"])) for d in ds_]
        tk = [(a, b) for a, b in tk if a is not None and b is not None]
        e = {"cond": cond, "k_eyes": ratio(tk), "eye1": float(np.mean([a >= 1 for a, _ in tk])),
             "eye1_teacher": float(np.mean([b >= 1 for _, b in tk])),
             "eyes_4": ratio([(num(d["student"]["eyes_4"]), num(d["teacher"]["eyes_4"])) for d in ds_]),
             "eyes_s": ratio([(num(d["student"][f"eyes_{SCALED[cond]}"]), num(d["teacher"][f"eyes_{SCALED[cond]}"]))
                              for d in ds_]),
             "R_elem": ratio([(num(d["student"]["R_elem"]), num(d["teacher"]["R_elem"])) for d in ds_]),
             "R_out": ratio([(num(d["student"]["R_out"]), num(d["teacher"]["R_out"])) for d in ds_])}
        table.append({"part": "wspace", **e})
        md.append(f"| {NAMES[cond]} | {e['k_eyes']:.2f} | {e['eye1']:.2f} | {e['eyes_4']:.2f} | {e['eyes_s']:.2f} | "
                  f"{e['R_elem']:.2f} | {e['R_out']:.2f} |")
    md += ["", f"教師の目 ≥ 1 は {table[0]['eye1_teacher']:.2f}。", ""]
    # 2. round trip: old (eye_zoom) and new
    oldrt = list(csv.DictReader((EZ / "roundtrip_scores.csv").open(newline="")))
    newrt = list(csv.DictReader((OUT / "roundtrip_scores.csv").open(newline="")))

    def mean(rows, cond, m):
        v = [float(r[m]) for r in rows if r["cond"] == cond and r["sample"] in with_eyes and r[m] not in ("", "nan")]
        return float(np.mean(v))

    md += ["## 2. 逆変換の精度（教師 V2 の往復、元との差）", "",
           "元の教師：eyes・R_elem・R_out = " + "・".join(f"{mean(oldrt, 'orig', m):.3f}" for m in ("eyes", "R_elem_4", "R_out")),
           "", "| 条件 | 方法 | eyes | R_elem | R_out |", "|---|---|---|---|---|"]
    for cond in [k for k in ez.CONDS if k != "x1"]:
        for lab, rows_ in (("制御点だけ", oldrt), (f"{M} 点で当てはめ", newrt)):
            d = [mean(rows_, cond, m) - mean(oldrt, "orig", m) for m in ("eyes", "R_elem_4", "R_out")]
            table.append({"part": "roundtrip", "cond": cond, "method": lab, "eyes": d[0], "R_elem": d[1], "R_out": d[2]})
            md.append(f"| {NAMES[cond]} | {lab} | {d[0]:+.3f} | {d[1]:+.3f} | {d[2]:+.3f} |")
    md.append("")
    # 3. the generations moved back with the new method, original space
    teacher = ez.teacher_rows()
    old_rows = list(csv.DictReader((EZ / "scores.csv").open(newline="")))
    new_rows = list(csv.DictReader((OUT / "scores.csv").open(newline="")))
    for kind, title in (("raw", "精製の前"), ("F1", "F1 の精製の後")):
        md += [f"## 3. 密な点で逆変換し直した生成（元の空間、{title}）", "",
               "| 条件 | 逆変換 | 目の本数比 | 目 ≥ 1 | eyes | R_elem | R_out | F4 |", "|---|---|---|---|---|---|---|---|"]
        for cond in ez.CONDS:
            for lab, rows_ in (("制御点だけ", old_rows), (f"{M} 点", new_rows)):
                if cond == "x1" and rows_ is new_rows:
                    continue
                sel = [r for r in rows_ if r["cond"] == cond and r["kind"] == kind and r["sample"] in with_eyes]
                if not sel:
                    continue
                e = ez.summary_of(sel, teacher)
                table.append({"part": f"orig_{kind}", "cond": cond, "method": lab, **e})
                md.append(f"| {NAMES[cond]} | {lab if cond != 'x1' else '—'} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | "
                          f"{e['eyes']:.2f} | {e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
        md.append("")
    fields = list(dict.fromkeys(k for r in table for k in r))
    with (OUT / "table.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="")
        wr.writeheader()
        wr.writerows(table)
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    print(OUT / "report_tables.md")
    return 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sys.exit({"wspace": wspace, "roundtrip": roundtrip, "reinv": reinv, "score": score, "report": report}[sys.argv[1]]())
