"""Two checks on the existing outputs, CPU only (the user's request of 12/17, before deciding on the Looped
Transformer test).

1. tol: the tolerance of R_elem. R_elem as tools/swiftsketch_final_summary.part_recall (the ink of the w5 PNG,
   skeletonized by load_ink; an element contour pixel counts if the ink is within TOL px), with TOL in TOLS. The
   element contours themselves are unchanged (SAM 3 mask boundary minus the pixels within 4 px of the outline,
   >= 30 px: train_refine_stages.Reference). Per image: R_elem (mean over its contours), eyes and nose (the recall
   of the contour of that name; elephant's "eye" counts as eyes). Retention = mean student / mean teacher at the
   same TOL, over the images where both are defined.
      train_refine_stages (train120 and opt120, n = 16, 24, 32): raw_iii500, iii500, F1 against teacher V2;
          raw_ii500, ii500, F1cs against teacher ControlSketch (train_refine_stages.TEACHER_OF)
      memorize50 (its 50 training images, guidance 2.5, no refinement, against teacher V2 as its report):
          (iii) 500 fine-tuned at 2e-5 for 10K (memorize50/gen/iii500/s10000_g2.5) and (a) direct prediction from
          scratch at 35K (memorize50_arch/gen/a_direct/s35000_g2.5)
   At TOL 4 the R_elem of every image is checked against the per_image CSVs it was reported from.

2. strokes: the strokes of the students assigned to the elements as tools/teacher_stroke_spread.py (POINTS points
   per stroke, a point to the smallest element mask dilated by 4 px that holds it, "other" if none, a stroke to
   the label of most of its points), on both sets of train_refine_stages (the student SVGs are on the 224 canvas:
   scaled to 512). Per image and element of R_elem: k = the strokes assigned to it. Also, apart from that
   assignment, "outline" = the strokes with most of their points within 4 px of the outline contour.
   Per (set, method, n, element): mean k of the student, of its teacher, their ratio, and the share of images
   with k >= 1.

    tol            OUT/tol_per_image.csv, OUT/tol_retention.csv
    strokes        OUT/strokes_per_image.csv, OUT/strokes_summary.csv
    report         OUT/report.md
OUT = outputs/swiftsketch_eval/tolerance_strokes. Run with CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 10.
"""

import csv
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

OUT = trs.EV / "tolerance_strokes"
TOLS = (2, 4, 6, 8, 12)
NS = (16, 24, 32)
STUDENTS = trs.STUDENTS
ALIASES = {"eye": "eyes"}
FOCUS = ("eyes", "nose")
MEM = trs.EV / "memorize50"
MEM_RUNS = {"iii500_2e-5_10K": MEM / "gen/iii500/s10000_g2.5",
            "a_direct_35K": trs.EV / "memorize50_arch/gen/a_direct/s35000_g2.5"}
WORKERS = int(os.environ.get("TS_WORKERS", "8"))


# ---------------------------------------------------------------- 1. tolerance (geometry tested)

def recalls_at(contours, dist, tols=TOLS):
    """{tol: {name: recall}} of contours given the distance (px) to the nearest ink"""
    return {t: {name: float((c & (dist <= t)).sum() / c.sum()) for name, c in contours.items()} for t in tols}


def summarize(rec):
    """R_elem, eyes, nose of {name: recall} (nan if absent)"""
    out = {"R_elem": float(np.mean(list(rec.values()))) if rec else float("nan")}
    for el in FOCUS:
        vals = [v for name, v in rec.items() if ALIASES.get(name, name) == el]
        out[el] = float(np.mean(vals)) if vals else float("nan")
    return out


_REFS = {}


def reference(image_set):
    if image_set not in _REFS:
        _REFS[image_set] = trs.Reference(image_set)
    return _REFS[image_set]


def tol_job(job):
    from scipy.ndimage import distance_transform_edt

    from measure_edge_prf import INK_THRESHOLD, load_ink

    group, image_set, method, n, cls, stem, png = job
    _, contours = reference(image_set)(cls, stem)
    ink = load_ink(Path(png), INK_THRESHOLD, True)
    dist = distance_transform_edt(~ink)
    rows = []
    for t, rec in recalls_at(contours, dist).items():
        rows.append({"group": group, "set": image_set, "method": method, "n": n, "class": cls, "sample": stem,
                     "tol": t, **summarize(rec)})
    return rows


def tol_jobs():
    jobs = []
    for image_set in trs.SETS:
        for method in (*trs.TEACHERS, *STUDENTS):
            for c, f in trs.items(image_set):
                s = Path(f).stem
                for n in NS:
                    jobs.append(("trs", image_set, method, n, c, s,
                                 str(trs.gen_dir(image_set, method) / c / s / f"n{n}_s{trs.SEED}_w5.png")))
    mem_rows = trs.rows_of(MEM / "lists/mem50.txt")
    for method, d in {"teacher_V2": trs.gen_dir("train", "teacher_V2"), **MEM_RUNS}.items():
        for c, f in mem_rows:
            s = Path(f).stem
            for n in NS:
                jobs.append(("mem50", "train", method, n, c, s, str(d / c / s / f"n{n}_s0_w5.png")))
    return jobs


def retention_table(rows):
    """[(group, set, method, n, tol, metric, student mean, teacher mean, retention)]"""
    vals = defaultdict(dict)
    for r in rows:
        for m in ("R_elem", *FOCUS):
            vals[(r["group"], r["set"], r["method"], int(r["n"]), int(r["tol"]), m)][r["sample"]] = float(r[m])
    out = []
    for (group, image_set, method, n, tol, m), st in sorted(vals.items()):
        if method.startswith("teacher"):
            continue
        teacher = vals[(group, image_set, trs.TEACHER_OF.get(method, "teacher_V2"), n, tol, m)]
        keys = [k for k in st if k in teacher and not np.isnan(st[k]) and not np.isnan(teacher[k])]
        s = float(np.mean([st[k] for k in keys]))
        t = float(np.mean([teacher[k] for k in keys]))
        out.append((group, image_set, method, n, tol, m, s, t, s / t))
    return out


def tol():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = tol_jobs()
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.imap(tol_job, jobs, chunksize=8) for r in rs]
    # the check: R_elem at 4 px against what was reported
    old = {}
    for n in NS:
        for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
            old[("trs", r["set"], r["method"], n, r["sample"])] = float(r["R_elem"])
    for r in csv.DictReader((MEM / "per_image.csv").open(newline="")):
        if r.get("cond") == "iii500" and r.get("kind") == "gen_g2.5" and str(r.get("step")) == "10000":
            old[("mem50", "train", "iii500_2e-5_10K", int(r["n"]), r["sample"])] = float(r["R_elem"])
        if r.get("cond") == "iii500" and r.get("kind") == "teacher":
            old[("mem50", "train", "teacher_V2", int(r["n"]), r["sample"])] = float(r["R_elem"])
    for r in csv.DictReader((trs.EV / "memorize50_arch/per_image.csv").open(newline="")):
        if r.get("cond") == "a_direct" and r.get("kind") == "gen_g2.5" and str(r.get("step")) == "35000":
            old[("mem50", "train", "a_direct_35K", int(r["n"]), r["sample"])] = float(r["R_elem"])
    worst, checked = 0.0, 0
    for r in rows:
        k = (r["group"], r["set"], r["method"], r["n"], r["sample"])
        if r["tol"] == 4 and k in old and not np.isnan(old[k]):
            worst = max(worst, abs(r["R_elem"] - old[k]))
            checked += 1
    with (OUT / "tol_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "tol_retention.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "set", "method", "n", "tol", "metric", "student", "teacher", "retention"])
        w.writerows(retention_table(rows))
    (OUT / "tol_check.json").write_text(json.dumps({"checked_images": checked, "max_abs_diff_R_elem_tol4": worst}))
    print(f"{len(rows)} rows; tol 4 against the reported R_elem: {checked} images, max |diff| {worst:.1e}")
    return 0 if checked and worst < 1e-9 else 1


# ---------------------------------------------------------------- 2. strokes

class SetMasks:
    """teacher_stroke_spread.Masks for either set"""

    def __init__(self, image_set):
        self.image_set = image_set

    def __call__(self, cls, stem):
        from scipy.ndimage import binary_dilation, binary_erosion

        import swiftsketch_final_summary as summary
        from make_review_c2c3_figure import to_original
        import teacher_stroke_spread as tss

        outline, contours = reference(self.image_set)(cls, stem)
        mask = trs.npz_mask(self.image_set, cls, stem)
        run = trs.run_dir(self.image_set, cls, stem)
        meta = json.loads((run / "meta.json").read_text())
        cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
        masks = np.load(cache / f"masks_{meta['segmentation_key']}.npz")
        names = list(masks["names"])
        config = summary.reframe(mask)
        disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= tss.SIGMA
        full, dilated, areas, edges = {}, {}, {}, {}
        for name in trs.element_names(meta):
            if name not in names:
                continue
            m = to_original(masks[f"mask_{names.index(name):04d}"], config)
            if not m.any():
                continue
            full[name], dilated[name], areas[name] = m, binary_dilation(m, disk), float(m.sum())
            edges[name] = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
        return {"shape": mask.shape, "scale": float(np.sqrt((mask > 0).sum())), "full": full, "dilated": dilated,
                "areas": areas, "edges": edges, "contours": contours, "outline": outline}


def svg_512(text):
    """the SVG text with its coordinates on the 512 canvas (the students' SVGs are 224)"""
    width = float(re.search(r'<svg[^>]*\swidth="([\d.]+)"', text).group(1))
    if width == 512:
        return text
    f = 512 / width
    return re.sub(r'(<path[^>]*\sd=")([^"]+)"',
                  lambda m: m.group(1) + re.sub(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?",
                                                lambda x: repr(float(x.group(0)) * f), m.group(2)) + '"', text)


def outline_strokes(strokes, outline_dist, shape, tol=4.0):
    """the number of strokes with most of their points within tol px of the outline contour"""
    h, w = shape
    k = 0
    for _, _, pts in strokes:
        xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
        k += int((outline_dist[yi, xi] <= tol).mean() > 0.5)
    return k


def stroke_job(job):
    from scipy.ndimage import distance_transform_edt

    import teacher_stroke_spread as tss

    image_set, cls, stem = job
    ref = SetMasks(image_set)(cls, stem)
    odist = distance_transform_edt(~ref["outline"])
    rows = []
    for method in (*trs.TEACHERS, *STUDENTS):
        for n in NS:
            svg = (trs.gen_dir(image_set, method) / cls / stem / f"n{n}_s{trs.SEED}.svg").read_text()
            strokes, erows = tss.measure(ref, svg_512(svg), n)
            base = {"set": image_set, "method": method, "n": n, "class": cls, "sample": stem}
            for name, r in erows.items():
                rows.append({**base, "element": ALIASES.get(name, name), "k": r["k"]})
            rows.append({**base, "element": "outline", "k": outline_strokes(strokes, odist, ref["shape"])})
            rows.append({**base, "element": "other", "k": sum(lab == tss.OTHER for lab, _, _ in strokes)})
    return rows


def stroke_summary(rows):
    """[(set, method, n, element, images, student mean k, teacher mean k, ratio, share k>=1 student, teacher)]"""
    k = defaultdict(dict)
    for r in rows:
        k[(r["set"], r["method"], int(r["n"]), r["element"])].setdefault(r["sample"], 0)
        k[(r["set"], r["method"], int(r["n"]), r["element"])][r["sample"]] += int(r["k"])
    out = []
    for (image_set, method, n, el), st in sorted(k.items()):
        if method.startswith("teacher"):
            continue
        te = k[(image_set, trs.TEACHER_OF[method], n, el)]
        keys = sorted(set(st) & set(te))
        s = float(np.mean([st[x] for x in keys]))
        t = float(np.mean([te[x] for x in keys]))
        out.append((image_set, method, n, el, len(keys), s, t, s / t if t else float("nan"),
                    float(np.mean([st[x] >= 1 for x in keys])), float(np.mean([te[x] >= 1 for x in keys]))))
    return out


def strokes():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, c, Path(f).stem) for s in trs.SETS for c, f in trs.items(s)]
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.imap(stroke_job, jobs, chunksize=4) for r in rs]
    with (OUT / "strokes_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "strokes_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "method", "n", "element", "images", "student_k", "teacher_k", "ratio",
                    "student_share_k1", "teacher_share_k1"])
        w.writerows(stroke_summary(rows))
    print(f"{len(rows)} rows -> {OUT / 'strokes_per_image.csv'}")
    return 0


# ---------------------------------------------------------------- report

NAMES = {**trs.NAMES, "iii500_2e-5_10K": "(iii) 500 微調整 2e-5 の 10K", "a_direct_35K": "(a) 直接予測 一から 35K"}


def report():
    ret = list(csv.DictReader((OUT / "tol_retention.csv").open(newline="")))
    chk = json.loads((OUT / "tol_check.json").read_text())
    md = ["# 許容距離と保持率・生徒の線の配り方", "",
          "tools/tolerance_strokes.py。既存の出力（`train_refine_stages`・`memorize50`・`memorize50_arch`）から CPU で。"
          "保持率は同じ許容距離の教師の平均で割った値（(iii) 500・F1・50 枚の試験は教師 V2、(ii) 500・F1cs は教師 "
          f"ControlSketch）。許容距離 4 px の R_elem は報告済みの値と一致（{chk['checked_images']} 枚、最大の差 "
          f"{chk['max_abs_diff_R_elem_tol4']:.1e}）。要素の輪郭そのもの（外形から 4 px を除く）は変えていない。", ""]
    for metric in ("R_elem", *FOCUS):
        md += [f"## 1. {metric} の保持率（許容距離 {'・'.join(map(str, TOLS))} px）", ""]
        for group, sets in (("trs", trs.SETS), ("mem50", ("train",))):
            for image_set in sets:
                title = trs.NAMES[image_set] if group == "trs" else "50 枚の試験（学習画像、精製なし）"
                md += [f"### {title}", "", "| モデル | n | " + " | ".join(f"{t} px" for t in TOLS) +
                       " | 教師 " + "・".join(f"{t}" for t in TOLS) + " |", "|---|---|" + "---|" * (len(TOLS) + 1)]
                methods = STUDENTS if group == "trs" else tuple(MEM_RUNS)
                for method in methods:
                    for n in NS:
                        rr = {int(r["tol"]): r for r in ret if r["group"] == group and r["set"] == image_set and
                              r["method"] == method and int(r["n"]) == n and r["metric"] == metric}
                        md.append(f"| {NAMES[method]} | {n} | " +
                                  " | ".join(f"{float(rr[t]['retention']):.2f}" for t in TOLS) + " | " +
                                  "・".join(f"{float(rr[t]['teacher']):.2f}" for t in TOLS) + " |")
                md.append("")
    path = OUT / "strokes_summary.csv"
    if path.exists():
        ss = list(csv.DictReader(path.open(newline="")))
        md += ["## 2. 部位ごとの線の本数（生徒 / 教師、比、1 本以上ある画像の割合 生徒・教師）", "",
               "teacher_stroke_spread.py と同じ割り当て（要素のマスクを 4 px 広げ、点の多数で線を割り当てる）。outline は"
               "割り当てとは別に、点の過半が外形の輪郭から 4 px 以内の線。other はどの要素のマスクにも入らない線。"
               "教師の本数は R_elem で測る要素がある画像だけで平均。", ""]
        for image_set in trs.SETS:
            md += [f"### {trs.NAMES[image_set]}", "", "| モデル | n | eyes | nose | outline | other |", "|---|---|---|---|---|---|"]
            for method in STUDENTS:
                for n in NS:
                    cells = []
                    for el in (*FOCUS, "outline", "other"):
                        r = [x for x in ss if x["set"] == image_set and x["method"] == method and int(x["n"]) == n
                             and x["element"] == el]
                        if not r:
                            cells.append("")
                            continue
                        r = r[0]
                        cells.append(f"{float(r['student_k']):.2f} / {float(r['teacher_k']):.2f}（{float(r['ratio']):.2f}、"
                                     f"{float(r['student_share_k1']):.2f}・{float(r['teacher_share_k1']):.2f}）")
                    md.append(f"| {NAMES[method]} | {n} | " + " | ".join(cells) + " |")
            md.append("")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print(OUT / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit({"tol": tol, "strokes": strokes, "report": report}[sys.argv[1]]())
