"""Per element recall of the sketches of tools/train_refine_stages.py (CPU, from the images already made; the user's
request of 12/14: which elements are lost, are the small ones lost more).

For each (set, method, n, image, element): the share of the element contour (as R_elem: SAM 3 mask boundary minus
the pixels within 4 px of the outline, elements with >= 30 contour pixels) within 4 px of the sketch's ink, and the
contour's pixel count -> OUT/per_element_n<N>.csv. R_elem of an image is the mean of its rows (checked against
per_image_n<N>.csv).

    elements N     the CSV
    summary N...   OUT/elements_summary.md: per element name and per class, the retention (student mean / teacher
                   mean) of (iii) 500 and (ii) 500 before and after the refinement, train and heldout; the Spearman
                   correlation of the element's contour size and its retention

Usage: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 python tools/train_refine_stages_elements.py elements 16
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

OUT = trs.OUT
PAIRS = {"raw_iii500": "teacher_V2", "iii500": "teacher_V2", "raw_ii500": "teacher_CS", "ii500": "teacher_CS"}


def elements(n):
    from scipy.ndimage import distance_transform_edt

    import swiftsketch_final_summary as summary
    from measure_edge_prf import INK_THRESHOLD, load_ink

    old = {(r["set"], r["method"], r["sample"]): float(r["R_elem"])
           for r in csv.DictReader((OUT / f"per_image_n{n}.csv").open(newline=""))}
    rows, worst = [], 0.0
    for image_set in trs.SETS:
        reference = trs.Reference(image_set)
        for method in trs.METHODS:
            for cls, f in trs.items(image_set):
                s = Path(f).stem
                png = trs.gen_dir(image_set, method) / cls / s / f"n{n}_s{trs.SEED}_w5.png"
                _, contours = reference(cls, s)
                ink = load_ink(png, INK_THRESHOLD, True)
                near = distance_transform_edt(~ink) <= summary.SIGMA
                rec = []
                for name, c in contours.items():
                    r = float((c & near).sum() / c.sum())
                    rec.append(r)
                    rows.append({"set": image_set, "method": method, "n": n, "class": cls, "sample": s,
                                 "element": name, "contour_px": int(c.sum()), "recall": r})
                if rec:
                    worst = max(worst, abs(np.mean(rec) - old[(image_set, method, s)]))
    path = OUT / f"per_element_n{n}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}; the largest |mean - R_elem of per_image| {worst:.1e}")
    return 0


def summary(ns):
    from scipy.stats import spearmanr

    md = ["# 構成要素ごとの保持率（学習画像 120・取り分け 120、乱数 0、CPU で生成）", "",
          "保持率 = 生徒の再現率の平均 ÷ その教師の再現率の平均（同じ画像・同じ構成要素）。"
          "輪郭の大きさは、外形の 4 px 以内を除いた構成要素の輪郭の画素数（1 枚の中央値）。", ""]
    for n in ns:
        v = defaultdict(list)
        size = defaultdict(list)
        for r in csv.DictReader((OUT / f"per_element_n{n}.csv").open(newline="")):
            v[(r["set"], r["method"], r["element"])].append(float(r["recall"]))
            if r["method"] == "teacher_V2":
                size[(r["set"], r["element"])].append(int(r["contour_px"]))
        md += [f"## n = {n}", ""]
        per = defaultdict(list)
        for r in csv.DictReader((OUT / f"per_image_n{n}.csv").open(newline="")):
            per[(r["set"], r["method"], r["class"])].append(float(r["R_elem"]))
        classes = sorted({k[2] for k in per})
        md += ["### クラスごとの R_elem の保持率（per_image の R_elem から）", "",
               "| 組 | 生徒 | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
        for image_set in trs.SETS:
            for m, t in PAIRS.items():
                md.append(f"| {trs.NAMES[image_set]} | {trs.NAMES[m]} | " + " | ".join(
                    f"{np.nanmean(per[(image_set, m, c)]) / np.nanmean(per[(image_set, t, c)]):.2f}" for c in classes) + " |")
            for t in ("teacher_V2", "teacher_CS"):
                md.append(f"| {trs.NAMES[image_set]} | {trs.NAMES[t]}（R_elem そのもの） | " + " | ".join(
                    f"{np.nanmean(per[(image_set, t, c)]):.3f}" for c in classes) + " |")
        md.append("")
        for image_set in trs.SETS:
            names = sorted({k[2] for k in v if k[0] == image_set}, key=lambda e: -len(v[(image_set, "teacher_V2", e)]))
            names = [e for e in names if len(v[(image_set, "teacher_V2", e)]) >= 10]
            md += [f"### {trs.NAMES[image_set]}（10 枚以上にある構成要素）", "",
                   "| 構成要素 | 枚数 | 輪郭の画素数 | 教師 V2 | (iii) 前 | (iii) 後 | 教師 CS | (ii) 前 | (ii) 後 |",
                   "|---|---|---|---|---|---|---|---|---|"]
            ret = {m: [] for m in PAIRS}
            px = []
            for e in names:
                cells = []
                for m, t in PAIRS.items():
                    ret[m].append(np.mean(v[(image_set, m, e)]) / np.mean(v[(image_set, t, e)]))
                px.append(np.median(size[(image_set, e)]))
                md.append(f"| {e} | {len(v[(image_set, 'teacher_V2', e)])} | {px[-1]:.0f} | "
                          f"{np.mean(v[(image_set, 'teacher_V2', e)]):.2f} | {ret['raw_iii500'][-1]:.2f} | "
                          f"{ret['iii500'][-1]:.2f} | {np.mean(v[(image_set, 'teacher_CS', e)]):.2f} | "
                          f"{ret['raw_ii500'][-1]:.2f} | {ret['ii500'][-1]:.2f} |")
            md += ["", "輪郭の大きさと保持率の Spearman の順位相関（構成要素の名前ごと）：" + "、".join(
                f"{trs.NAMES.get(m, m)} ρ {spearmanr(px, ret[m]).statistic:+.2f}（p {spearmanr(px, ret[m]).pvalue:.2g}）"
                for m in PAIRS), ""]
    (OUT / "elements_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    args = sys.argv[1:]
    sys.path.insert(0, str(trs.REPO / "tools"))
    if args[:1] == ["elements"] and len(args) == 2:
        return elements(int(args[1]))
    if args[:1] == ["summary"] and len(args) > 1:
        return summary([int(a) for a in args[1:]])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
