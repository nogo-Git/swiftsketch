"""Tables of outputs/real_images/report.md (plan.md §5, comments.md): the real photos (COCO, eval/per_image_s0.csv)
against the SDXL images of the same classes, seed 0.

SDXL references (all computed with the same metric code):
    V2 / CS  airplane, bicycle, elephant, horse: outputs/main_v2/summary/per_image.csv (the evaluation images, 5 each)
             bird, cat, dog: outputs/swiftsketch_eval/final/summary/per_image.csv set opt120 (held-out SDXL training
             style images, 20 each; CS there is ControlSketch from the npz teacher run, w5)
    SwiftSketch (iii) 500 / F1: outputs/auto_improve/final_eval/summary/per_image.csv (held-out 600 for bird, cat,
             dog, elephant; unseen 40 for airplane, bicycle, horse; w5)
    SAM 3 element counts (K, dropped parts): the V2_n16_s0 runs' meta.json (main_v2 runs; opt_compare T16_s0 runs for
             bird / cat / dog)

    python tools/real_images_report.py  -> outputs/real_images/eval/report_tables.md
"""

import csv
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
O = REPO / "outputs"
TRAIN = ("bird", "cat", "dog", "elephant")
ONLY = ("airplane", "bicycle", "horse")
GROUPS = {"学習クラス（bird・cat・dog・elephant）": TRAIN, "評価だけのクラス（airplane・bicycle・horse）": ONLY}
MET = ("F4", "P4", "R4", "Recognition", "DreamSim", "MS-SSIM", "R_out", "R_elem")
NS = (16, 24, 32)


def f(x):
    try:
        v = float(x)
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def real():
    rows = list(csv.DictReader((O / "real_images/eval/per_image_s0.csv").open()))
    for r in rows:
        r["method"] = {"KM": "CS", "SWiii500": "iii500", "SWF1": "F1"}.get(r["method"], r["method"])
    return rows


def sdxl():
    out = []
    for r in csv.DictReader((O / "main_v2/summary/per_image.csv").open()):
        if r["method"] in ("V2", "CS") and r["seed"] == "0" and r["class"] in ("airplane", "bicycle", "elephant", "horse"):
            out.append({**r, "DreamSim": r["DreamSIM"]})
    for r in csv.DictReader((O / "swiftsketch_eval/final/summary/per_image.csv").open()):
        if r["set"] == "opt120" and r["method"] in ("V2", "CS") and r["class"] in ("bird", "cat", "dog"):
            out.append({**r, "image": r["sample"]})
    for r in csv.DictReader((O / "auto_improve/final_eval/summary/per_image.csv").open()):
        if r["method"] in ("iii500", "F1") and r["seed"] == "0" and (
                (r["set"] == "heldout" and r["class"] in TRAIN) or (r["set"] == "unseen40" and r["class"] in ONLY)):
            out.append({**r, "image": r["sample"]})
    return out


def mean(rows, m):
    v = [f(r[m]) for r in rows if f(r.get(m)) is not None]
    return st.mean(v) if v else float("nan")


def per_image_mean(rows, m):
    """mean over images of the mean over n (each image weighs the same)"""
    by = defaultdict(list)
    for r in rows:
        if f(r.get(m)) is not None:
            by[r["image"]].append(f(r[m]))
    return st.mean(st.mean(v) for v in by.values()) if by else float("nan")


def class_balanced(rows, m, classes):
    """mean over the classes of the per-image mean (the SDXL sets have 5 or 20 images per class)"""
    v = [per_image_mean([r for r in rows if r["class"] == c], m) for c in classes]
    v = [x for x in v if not math.isnan(x)]
    return st.mean(v) if v else float("nan")


def paired_gap(rows, m, a="V2", b="CS"):
    """per image mean over n of a - b, mean and standard error"""
    by = defaultdict(dict)
    for r in rows:
        if f(r.get(m)) is not None:
            by[(r["image"], r["n"])][r["method"]] = f(r[m])
    img = defaultdict(list)
    for (i, n), d in by.items():
        if a in d and b in d:
            img[i].append(d[a] - d[b])
    d = [st.mean(v) for v in img.values()]
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    return st.mean(d), st.stdev(d) / math.sqrt(len(d)), len(d)


def counts(root, cls):
    ks, dropped = [], defaultdict(int)
    for meta in glob.glob(str(root / cls / "*/*/meta.json")):
        m = json.loads(Path(meta).read_text())
        ks.append(len([p for p in m["effective_parts"] if p["name"] != "outline"]))
        for d in m.get("sam_dropped_parts", []):
            dropped[d] += 1
    return ks, dropped


def main():
    R, S = real(), sdxl()
    L = ["# 実画像の評価の表（seed 0、n 16・24・32 の平均、クラスの重みをそろえた平均）", ""]
    variants = {"全 34 枚": R,
                "マスクの失敗を除く（RMBG と COCO のマスクの IoU ≥ 0.5、26 枚）": [r for r in R if float(r["mask_iou_coco"]) >= 0.5]}
    for vname, rr in variants.items():
        L += [f"## V2・CS：実画像と SDXL（{vname}）", ""]
        for g, classes in GROUPS.items():
            L += [f"### {g}", "", "| 手法 | 画像 | " + " | ".join(MET) + " |", "|---" * (len(MET) + 2) + "|"]
            for meth in ("V2", "CS"):
                for name, rows in (("実画像", rr), ("SDXL", S)):
                    sub = [r for r in rows if r["method"] == meth and r["class"] in classes]
                    L.append(f"| {meth} | {name} | " + " | ".join(f"{class_balanced(sub, m, classes):.3f}" for m in MET) + " |")
            L += ["", "V2 − CS（画像ごとの対応のある差 ± 標準誤差）", "", "| 画像 | " + " | ".join(MET) + " |",
                  "|---" * (len(MET) + 1) + "|"]
            for name, rows in (("実画像", rr), ("SDXL", S)):
                sub = [r for r in rows if r["class"] in classes]
                cells = []
                for m in MET:
                    g_, se, k = paired_gap(sub, m)
                    cells.append(f"{g_:+.3f} ± {se:.3f}")
                L.append(f"| {name}（{k} 枚） | " + " | ".join(cells) + " |")
            L.append("")
        L += ["### n ごとの V2 − CS（実画像、全クラス）", "", "| n | " + " | ".join(MET) + " |", "|---" * (len(MET) + 1) + "|"]
        for n in NS:
            sub = [r for r in rr if r["n"] == str(n)]
            L.append(f"| {n} | " + " | ".join(f"{paired_gap(sub, m)[0]:+.3f}" for m in MET) + " |")
        L.append("")
    L += ["## SwiftSketch：実画像と SDXL（学習クラスと評価だけのクラスに分ける）", "",
          "SDXL：学習クラスは取り分け 600 枚、評価だけのクラスは未知の 40 枚（同じクラスだけ）．", ""]
    for g, classes in GROUPS.items():
        L += [f"### {g}", "", "| 手法 | 画像 | " + " | ".join(MET) + " |", "|---" * (len(MET) + 2) + "|"]
        for meth, lab in (("iii500", "(iii) 500"), ("F1", "F1"), ("V2", "V2（参考）")):
            for name, rows in (("実画像", R), ("SDXL", S)):
                sub = [r for r in rows if r["method"] == meth and r["class"] in classes]
                L.append(f"| {lab} | {name} | " + " | ".join(f"{class_balanced(sub, m, classes):.3f}" for m in MET) + " |")
        L += ["", "F1 − (iii) 500（画像ごとの対応のある差 ± 標準誤差）", "", "| 画像 | " + " | ".join(MET) + " |",
              "|---" * (len(MET) + 1) + "|"]
        for name, rows in (("実画像", R), ("SDXL", S)):
            sub = [r for r in rows if r["class"] in classes]
            cells = []
            for m in MET:
                g_, se, k = paired_gap(sub, m, "F1", "iii500")
                cells.append(f"{g_:+.3f} ± {se:.3f}")
            L.append(f"| {name}（{k} 枚） | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## SAM 3 の要素の数（V2 n16 の実行、外形を除く）", "",
          "| クラス | 実画像 K（平均） | SDXL K（平均） | 実画像で落ちた要素（回数／枚数） | SDXL で落ちた要素（回数／枚数） |", "|---|---|---|---|---|"]
    for c in TRAIN[:3] + ("elephant",) + ONLY:
        rk, rd = counts(O / "real_images/runs/V2_n16_s0", c)
        sroot = O / "opt_compare/runs/T16_s0" if c in ("bird", "cat", "dog") else O / "main_v2/runs/V2_n16_s0"
        sk, sd = counts(sroot, c)
        fmt = lambda d, k: ", ".join(f"{p} {v}" for p, v in sorted(d.items(), key=lambda x: -x[1])) + f"（{k} 枚）"  # noqa: E731
        L.append(f"| {c} | {st.mean(rk):.1f} | {st.mean(sk):.1f} | {fmt(rd, len(rk))} | {fmt(sd, len(sk))} |")
    L.append("")
    path = O / "real_images/eval/report_tables.md"
    path.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
