"""Stroke index k and the part it goes to, teachers against students (CPU, from the existing outputs; the user's
request of 12/17: do the students not put strokes on the eyes and nose because the teachers' k-th strokes go to
different parts from image to image, so that a model predicting S^0 directly averages them into no part?).

Index k
    teachers  the order the diffusion models were trained in: the n-stroke SVG of the teacher (the text
              train_refine_stages.teacher_svg gives, the one in the npz for the training images) sorted with
              utils.sort_strokes(..., "contour_and_attn") with the mask and attn_map of the npz the SVG came from,
              as SwiftSketch/ncond/data_n.create_data_set (checked against memorize50's training cache)
    students  the order of the paths of the generated SVG (the model's output slots); refinement keeps the slots
Part of a stroke: the assignment of tools/teacher_stroke_spread.py (64 points, a point to the smallest element
mask dilated by 4 px, "other" if none, the stroke to the label of most of its points; elephant's "eye" is eyes) on
the 512 canvas, then the category: eyes or nose if assigned there; else "outline" if most of its points are
within 4 px of the outline contour; else the assigned element, or other.

Images: train_refine_stages' train120 and opt120. Methods: teacher_V2, raw_iii500, iii500, F1 (V2 side) and
teacher_CS, raw_ii500, ii500 (ControlSketch side).

    strokes        OUT/strokes.csv (one row per stroke), OUT/order_check.json
    summary        OUT/slots.csv (per set, method, class, n, k: images, the top category and its share, the
                   entropy of the categories in bits, the share of eyes, nose, outline, other) and OUT/report.md
OUT = outputs/swiftsketch_eval/stroke_index_parts. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 10.
"""

import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402
import tolerance_strokes as ts  # noqa: E402

OUT = trs.EV / "stroke_index_parts"
NS = (16, 24, 32)
SIDES = {"V2": ("teacher_V2", "raw_iii500", "iii500", "F1"), "CS": ("teacher_CS", "raw_ii500", "ii500")}
METHODS = SIDES["V2"] + SIDES["CS"]
FOCUS = ("eyes", "nose")
WORKERS = int(os.environ.get("SIP_WORKERS", "8"))


# ---------------------------------------------------------------- geometry and statistics (tested)

def category(label, on_outline):
    label = ts.ALIASES.get(label, label)
    if label in FOCUS:
        return label
    return "outline" if on_outline else label


def on_outline(pts, outline_dist, shape, tol=4.0):
    h, w = shape
    xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
    return bool((outline_dist[yi, xi] <= tol).mean() > 0.5)


def entropy(counts):
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values() if c) if total else float("nan")


def spearman(a, b):
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan"), float("nan")
    r = spearmanr(a[ok], b[ok])
    return float(r.correlation), float(r.pvalue)


# ---------------------------------------------------------------- the training order

def npz_for(image_set, method, cls, f):
    if image_set == "heldout":
        return (trs.OPT / "inputs" if method == "teacher_CS" else trs.data_root("heldout")) / cls / f
    return trs.data_root("train", method.split("_")[1]) / cls / f


def training_order(svg, npz):
    """the original path index at each slot k (utils.sort_strokes 'contour_and_attn', as data_n)"""
    sys.path.insert(0, str(trs.SS))
    import utils.sketch_utils as su

    entry = su.load_entry(str(npz))
    idx = su.sort_by_contour_and_attn(svg, entry["mask"], entry["attn_map"])
    return [int(i) for i in np.asarray(idx).reshape(-1)]


# ---------------------------------------------------------------- strokes

def image_job(job):
    from scipy.ndimage import distance_transform_edt

    import teacher_stroke_spread as tss

    image_set, cls, f = job
    stem = Path(f).stem
    ref = ts.SetMasks(image_set)(cls, stem)
    odist = distance_transform_edt(~ref["outline"])
    rows = []
    for method in METHODS:
        for n in NS:
            if method.startswith("teacher"):
                svg = trs.teacher_svg(image_set, method, cls, f, n)
                order = training_order(svg, npz_for(image_set, method, cls, f))
            else:
                svg = (trs.gen_dir(image_set, method) / cls / stem / f"n{n}_s{trs.SEED}.svg").read_text()
                order = list(range(n))
            strokes, _ = tss.measure(ref, ts.svg_512(svg), n)
            if sorted(order) != list(range(n)):
                raise SystemExit(f"{image_set} {method} {stem} n={n}: the order is not a permutation")
            for k, i in enumerate(order):
                label, share, pts = strokes[i]
                out = on_outline(pts, odist, ref["shape"])
                rows.append({"set": image_set, "method": method, "n": n, "class": cls, "sample": stem, "k": k,
                             "path": i, "label": ts.ALIASES.get(label, label), "on_outline": int(out),
                             "category": category(label, out)})
    return rows


def order_check():
    """the teacher order against memorize50's training cache (V2, its 50 images, svg_16s / 24s / 32s)"""
    import torch

    sys.path.insert(0, str(trs.SS))
    import utils.sketch_utils as su

    cache = torch.load(trs.EV / "memorize50/runs/iii500/data.pt")
    rows = trs.rows_of(trs.EV / "memorize50/lists/mem50.txt")
    args = json.loads((trs.EV / "memorize50/runs/iii500/args.json").read_text())
    keys = args["keys"]
    worst, checked, i = 0.0, 0, 0
    for cls, f in rows:
        for key in keys:
            n = int(key.split("_")[1][:-1])
            svg = trs.teacher_svg("train", "teacher_V2", cls, f, n)
            cp, size = su.extract_control_points_from_svg(svg)
            order = training_order(svg, npz_for("train", "teacher_V2", cls, f))
            mine = cp[order] * (args["canvas_width"] / size)
            from ncond.data_n import normalize_control_points

            mine = normalize_control_points(mine, args["canvas_width"], args["scaling_factor"])
            worst = max(worst, float((mine - cache["points"][i]).abs().max()))
            checked += 1
            i += 1
    out = {"checked": checked, "max_abs_diff": worst}
    (OUT / "order_check.json").write_text(json.dumps(out))
    print("order check", out, flush=True)
    return worst < 1e-5


def strokes():
    OUT.mkdir(parents=True, exist_ok=True)
    if not order_check():
        raise SystemExit("the teacher order does not match the training cache")
    jobs = [(s, c, f) for s in trs.SETS for c, f in trs.items(s)]
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.imap(image_job, jobs, chunksize=2) for r in rs]
    with (OUT / "strokes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} strokes -> {OUT / 'strokes.csv'}")
    return 0


# ---------------------------------------------------------------- summary

def slot_table(rows):
    """{(set, method, class, n, k): Counter of categories}"""
    c = defaultdict(Counter)
    for r in rows:
        c[(r["set"], r["method"], r["class"], int(r["n"]), int(r["k"]))][r["category"]] += 1
    return c


def slot_rows(c):
    out = []
    for key, cnt in sorted(c.items()):
        total = sum(cnt.values())
        top, top_n = cnt.most_common(1)[0]
        out.append({"set": key[0], "method": key[1], "class": key[2], "n": key[3], "k": key[4], "images": total,
                    "top": top, "top_share": top_n / total, "entropy": entropy(cnt),
                    **{f"share_{x}": cnt[x] / total for x in (*FOCUS, "outline", "other")}})
    return out


def focus_spread(rows, image_set, method, cls, n, part):
    """how the strokes of a part spread over the slots: (strokes, slots used, share in the 3 most used slots,
    normalized entropy of the slot of a part stroke: 0 = all in one slot, 1 = uniform over the n slots)"""
    ks = Counter(int(r["k"]) for r in rows if r["set"] == image_set and r["method"] == method and r["class"] == cls
                 and int(r["n"]) == n and r["category"] == part)
    total = sum(ks.values())
    if not total:
        return 0, 0, float("nan"), float("nan")
    top3 = sum(v for _, v in ks.most_common(3)) / total
    return total, len(ks), top3, entropy(ks) / math.log2(n)


def mean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def report():
    rows = list(csv.DictReader((OUT / "strokes.csv").open(newline="")))
    slots = slot_rows(slot_table(rows))
    with (OUT / "slots.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(slots[0]))
        w.writeheader()
        w.writerows(slots)
    by = {(s["set"], s["method"], s["class"], s["n"], s["k"]): s for s in slots}
    classes = sorted({r["class"] for r in rows})
    chk = json.loads((OUT / "order_check.json").read_text())
    md = ["# 線の番号 k と部位（教師と生徒）", "",
          "tools/stroke_index_parts.py。既存の出力から CPU で。教師の番号は学習のときの順（`contour_and_attn` で並べ替え、"
          f"memorize50 の学習のキャッシュと {chk['checked']} 本の SVG で一致、最大の差 {chk['max_abs_diff']:.1e}）。"
          "生徒の番号は出力の線の順（精製は順を変えない）。部位は teacher_stroke_spread と同じ割り当てで、"
          "eyes・nose に割り当てられた線はそのまま、ほかは点の過半が外形の輪郭から 4 px 以内なら outline、"
          "それ以外は割り当てられた部位か other。番号ごとの割合は、クラスごとの画像（学習画像・opt120 とも 20 枚）で数える。", ""]

    # 1. teachers
    md += ["## 1. 番号ごとの部位のそろい方（いちばん多い部位の割合・エントロピー、クラスと番号の平均）", "",
           "エントロピーはビット。すべての画像で同じ部位なら割合 1・エントロピー 0。", "",
           "| 画像 | 線 | n | 割合 | エントロピー |", "|---|---|---|---|---|"]
    for image_set in trs.SETS:
        for method in METHODS:
            for n in NS:
                ss = [s for s in slots if s["set"] == image_set and s["method"] == method and s["n"] == n]
                md.append(f"| {trs.NAMES[image_set]} | {trs.NAMES.get(method, method)} | {n} | "
                          f"{mean(s['top_share'] for s in ss):.2f} | {mean(s['entropy'] for s in ss):.2f} |")
    md += ["", "### eyes・nose の線がどの番号に行くか（教師、学習画像、クラスの平均）", "",
           "本数 = 20 枚の eyes（nose）の線の合計、使う番号の数、上位 3 つの番号に入る割合、"
           "番号の分布のエントロピー ÷ log2 n（0 = 1 つの番号に集中、1 = n 個に一様）", "",
           "| 線 | 部位 | n | 本数 | 使う番号 | 上位 3 の割合 | 正規化エントロピー |", "|---|---|---|---|---|---|---|"]
    for method in ("teacher_V2", "teacher_CS", "raw_iii500", "iii500", "raw_ii500", "ii500"):
        for part in FOCUS:
            for n in NS:
                vals = [focus_spread(rows, "train", method, c, n, part) for c in classes]
                vals = [v for v in vals if v[0]]
                if not vals:
                    continue
                md.append(f"| {trs.NAMES.get(method, method)} | {part} | {n} | {mean(v[0] for v in vals):.1f} | "
                          f"{mean(v[1] for v in vals):.1f} | {mean(v[2] for v in vals):.2f} | {mean(v[3] for v in vals):.2f} |")

    # 2. students against the training teacher, slot by slot
    md += ["", "## 2. 生徒の other と、学習の教師の番号ごとのばらつき", "",
           "同じクラス・n・番号 k で、学習画像の教師（(iii) 系は V2、(ii) 系は ControlSketch）のエントロピーと、"
           "生徒の線が other に落ちる割合・eyes か nose に行く割合を並べる。ばらつきの上位半分と下位半分の番号で生徒の"
           "other の割合を平均し、Spearman の相関（すべてのクラス・n・k をまとめる）を出す。", "",
           "| 画像 | 生徒 | 教師ばらつき 下半分の other | 上半分の other | 相関（エントロピー・other） | p | "
           "生徒 other 全体 | 教師 other 全体 |", "|---|---|---|---|---|---|---|---|"]
    for image_set in trs.SETS:
        for side, methods in SIDES.items():
            teacher = methods[0]
            for method in methods[1:]:
                ent, oth, low, high, t_oth = [], [], [], [], []
                for c in classes:
                    for n in NS:
                        es = [by[("train", teacher, c, n, k)]["entropy"] for k in range(n)]
                        med = float(np.median(es))
                        for k in range(n):
                            s = by[(image_set, method, c, n, k)]
                            ent.append(es[k])
                            oth.append(s["share_other"])
                            (high if es[k] > med else low).append(s["share_other"])
                            t_oth.append(by[(image_set, teacher, c, n, k)]["share_other"])
                rho, p = spearman(ent, oth)
                md.append(f"| {trs.NAMES[image_set]} | {trs.NAMES[method]} | {mean(low):.2f} | {mean(high):.2f} | "
                          f"{rho:+.2f} | {p:.1e} | {mean(oth):.2f} | {mean(t_oth):.2f} |")

    # 3. where the teachers' eyes / nose slots go in the students
    md += ["", "## 3. 教師で eyes・nose がいちばん多い番号に、生徒は何を引くか", "",
           "学習画像の教師で、ある番号 k のいちばん多い部位が eyes（nose）だった番号（クラス・n ごと）について、"
           "その番号の教師の eyes（nose）の割合と、同じ番号の生徒の部位の割合の平均。", "",
           "| 画像 | 側 | 部位 | 番号の数 | 教師の割合 | 生徒 | 生徒の同じ部位 | 生徒の other | 生徒の outline |",
           "|---|---|---|---|---|---|---|---|---|"]
    for image_set in trs.SETS:
        for side, methods in SIDES.items():
            teacher = methods[0]
            for part in FOCUS:
                keys = [(c, n, k) for c in classes for n in NS for k in range(n)
                        if by[("train", teacher, c, n, k)]["top"] == part]
                if not keys:
                    md.append(f"| {trs.NAMES[image_set]} | {side} | {part} | 0 | | | | | |")
                    continue
                tshare = mean(by[("train", teacher, c, n, k)][f"share_{part}"] for c, n, k in keys)
                for method in methods[1:]:
                    ss = [by[(image_set, method, c, n, k)] for c, n, k in keys]
                    md.append(f"| {trs.NAMES[image_set]} | {side} | {part} | {len(keys)} | {tshare:.2f} | "
                              f"{trs.NAMES[method]} | {mean(s[f'share_{part}'] for s in ss):.2f} | "
                              f"{mean(s['share_other'] for s in ss):.2f} | {mean(s['share_outline'] for s in ss):.2f} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print(OUT / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit({"strokes": strokes, "summary": report}[sys.argv[1]]())
