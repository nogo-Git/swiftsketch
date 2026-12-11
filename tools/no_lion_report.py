#!/usr/bin/env python3
"""Scores without the lion class (the user's request of 12/11), on the CPU from existing per-image scores only.

Inputs (read only):
  outputs/seen_unseen_large/report_20261210_0900/per_image.csv   (V2, ControlSketch, SwiftSketch models; 12/10 09:00)
  outputs/cs_f1/per_image_F1cs_n16.csv       (F1cs, GPU generation: Seen / Unseen, seed 0, n = 16)
  outputs/cs_f1/per_image_F1cs_cpu_all.csv   (F1cs, the rest; units under gen_cpu/ are CPU generation)
Output (new): outputs/seen_unseen_large/report_no_lion.md

Differences: A - B per image (paired), mean, standard error (stdev / sqrt(k)), two-sided Wilcoxon signed-rank p
(scipy.stats.wilcoxon, as tools/seen_unseen_report.py). Rounding half up to 3 digits.

    /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/no_lion_report.py
"""

import csv
import datetime as dt
import math
import statistics as st
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs/seen_unseen_large/report_20261210_0900/per_image.csv"
F1CS_GPU = REPO / "outputs/cs_f1/per_image_F1cs_n16.csv"
F1CS_ALL = REPO / "outputs/cs_f1/per_image_F1cs_cpu_all.csv"
OUT = REPO / "outputs/seen_unseen_large/report_no_lion.md"

METRICS = ["F4", "P4", "R4", "Recognition", "Top1", "Top3", "DreamSim", "MS-SSIM", "R_out", "R_elem"]
NAMES = {"V2": "V2", "CS": "ControlSketch", "public": "公開", "ii500": "(ii) 500", "iii500": "(iii) 500",
         "F1": "F1", "F1cs": "F1cs", "A": "A", "C2": "C2"}
SWIFT = ["public", "ii500", "iii500", "F1", "F1cs", "A", "C2"]
SEEN_CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]
UNSEEN_CLASSES = ["airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot"]


def r3(v):
    return "nan" if v != v else str(Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def sgn(v):
    s = r3(v)
    return s if s.startswith("-") or s == "nan" else "+" + s


def pfmt(p):
    return f"{p:.2g}"


def load():
    """{(set, method, seed, n): {sample: row}}, F1cs source {(set, seed, n): 'GPU'|'CPU'}"""
    idx = defaultdict(dict)
    src = {}
    with open(BASE) as f:
        for r in csv.DictReader(f):
            if r["method"] == "F1cs":
                continue
            idx[(r["set"], r["method"], int(r["seed"]), int(r["n"]))][r["sample"]] = r
    gpu_units = set()
    with open(F1CS_GPU) as f:
        for r in csv.DictReader(f):
            assert "/outputs/cs_f1/gen/" in r["sketch"], r["sketch"]
            k = (r["set"], int(r["seed"]), int(r["n"]))
            gpu_units.add(k)
            src[k] = "GPU"
            idx[(r["set"], "F1cs", *k[1:])][r["sample"]] = r
    with open(F1CS_ALL) as f:
        for r in csv.DictReader(f):
            k = (r["set"], int(r["seed"]), int(r["n"]))
            if k in gpu_units:
                continue
            cpu = "/outputs/cs_f1/gen_cpu/" in r["sketch"]
            src[k] = src.get(k) or ("CPU" if cpu else "GPU")
            assert src[k] == ("CPU" if cpu else "GPU"), k
            idx[(r["set"], "F1cs", *k[1:])][r["sample"]] = r
    return idx, src


def common(idx, keys, classes):
    have = [set(idx.get(k, {})) for k in keys]
    c = set.intersection(*have)
    any_rows = idx[keys[0]]
    return sorted(x for x in c if any_rows[x]["class"] in classes)


def mean_table(idx, units, methods, samples, seed=0):
    """units: [(set, n)] pooled; rows: methods"""
    lines = ["| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for m in methods:
        cells = []
        for k in METRICS:
            vals = [float(idx[(s, m, seed, n)][x][k]) for (s, n) in units for x in samples[(s, n)]]
            cells.append(r3(st.mean(vals)))
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    return lines


def diff_row(idx, units, a, b, samples, seed=0):
    cells = []
    for k in METRICS:
        d = [float(idx[(s, a, seed, n)][x][k]) - float(idx[(s, b, seed, n)][x][k])
             for (s, n) in units for x in samples[(s, n)]]
        p = wilcoxon(d).pvalue if any(v != 0 for v in d) else 1.0
        cells.append(f"{sgn(st.mean(d))}（{r3(st.stdev(d) / math.sqrt(len(d)))}、p {pfmt(p)}）")
    return f"| {NAMES[a]} − {NAMES[b]} | " + " | ".join(cells) + " |"


def seed_mean_table(idx, s, n, methods, classes):
    """per image mean over seeds 0-2, then mean over images (images every method has for every seed)"""
    keys = [(s, m, sd, n) for m in methods for sd in (0, 1, 2)]
    samples = common(idx, keys, classes)
    lines = [f"3 乱数の平均（画像ごとに乱数 0・1・2 の平均をとってから画像の平均。{len(samples)} 枚）：", "",
             "| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for m in methods:
        cells = []
        for k in METRICS:
            cells.append(r3(st.mean(st.mean(float(idx[(s, m, sd, n)][x][k]) for sd in (0, 1, 2)) for x in samples)))
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    return lines


def class_counts(idx, units, samples, m):
    cnt = defaultdict(int)
    for (s, n) in units:
        for x in samples[(s, n)]:
            cnt[idx[(s, m, 0, n)][x]["class"]] += 1
    return "、".join(f"{c} {cnt[c]}" for c in sorted(cnt))


def main():
    idx, src = load()
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = ["# ライオンを除いたスコア（Seen / Unseen 大規模評価、12/10 09:00 の集計 ＋ F1cs）", "",
         f"`tools/no_lion_report.py`（{now}、CPU、既存の画像ごとの値だけから計算。GPU は使っていない）", "",
         "- 入力：`outputs/seen_unseen_large/report_20261210_0900/per_image.csv`（V2・ControlSketch・SwiftSketch 系、"
         "12/10 09:00 の集計）、`outputs/cs_f1/per_image_F1cs_n16.csv`（F1cs の GPU の値）、"
         "`outputs/cs_f1/per_image_F1cs_cpu_all.csv`（F1cs のそれ以外）",
         "- 値は乱数 0（SwiftSketch 系の 3 乱数の平均の表は別に示す）。差は A − B、画像ごとの対応あり。"
         "平均（標準誤差、両側の Wilcoxon の符号順位検定の p）",
         "- 「n = 16・24」は、n = 16 と n = 24 の画像を 1 つの組にまとめた平均・差（各画像が 2 回入る）。"
         "n ごとの値も併記する",
         "- F1cs の採点はすべて CPU。生成は次のとおり（CPU は同じ乱数でも GPU と違う雑音を引くので、CPU の値は暫定）："]
    for s in ("seen", "unseen"):
        L.append("  - " + {"seen": "Seen", "unseen": "Unseen"}[s] + "：" + "、".join(
            f"乱数 {sd} n = {n} {src[(s, sd, n)]}" for sd in (0, 1, 2) for n in (16, 24, 32) if (s, sd, n) in src))
    L.append("")

    # 1. optimization
    L += ["## 1. 最適化（V2・ControlSketch）", ""]
    groups = [("全 14 クラス（Seen 600 ＋ Unseen 800 ＝ 1,400 枚）", ("seen", "unseen"), SEEN_CLASSES + UNSEEN_CLASSES),
              ("ライオンを除いた 13 クラス（1,300 枚）", ("seen", "unseen"),
               [c for c in SEEN_CLASSES + UNSEEN_CLASSES if c != "lion"])]
    for title, sets, classes in groups:
        L += [f"### {title}", ""]
        for ns in ((16,), (24,), (16, 24)):
            units = [(s, n) for s in sets for n in ns]
            samples = {(s, n): common(idx, [(s, "V2", 0, n), (s, "CS", 0, n)], classes) for (s, n) in units}
            tot = sum(len(v) for v in samples.values())
            label = "n = 16・24（まとめ）" if len(ns) > 1 else f"n = {ns[0]}"
            L += [f"#### {label}：{tot} 件（クラス：{class_counts(idx, units, samples, 'V2') if len(ns) == 1 else '上と同じ画像 × 2'}）", ""]
            L += mean_table(idx, units, ["V2", "CS"], samples)
            L += ["", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
                  diff_row(idx, units, "V2", "CS", samples), ""]
    for title, classes in (("n = 32：Seen 600 枚", SEEN_CLASSES),
                           ("n = 32：ライオンを除いた Seen 500 枚", [c for c in SEEN_CLASSES if c != "lion"])):
        units = [("seen", 32)]
        samples = {("seen", 32): common(idx, [("seen", "V2", 0, 32), ("seen", "CS", 0, 32)], classes)}
        L += [f"### {title}（{len(samples[('seen', 32)])} 枚。Unseen の n = 32 は V2・ControlSketch がそろっていない）", ""]
        L += mean_table(idx, units, ["V2", "CS"], samples)
        L += ["", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
              diff_row(idx, units, "V2", "CS", samples), ""]

    # 2. SwiftSketch
    L += ["## 2. SwiftSketch 系（Seen）", ""]
    for title, classes in (("Seen 600 枚", SEEN_CLASSES), ("ライオンを除いた Seen 500 枚", [c for c in SEEN_CLASSES if c != "lion"])):
        L += [f"### {title}", ""]
        for ns in ((16,), (24,), (16, 24)):
            units = [("seen", n) for n in ns]
            samples = {u: common(idx, [(u[0], m, 0, u[1]) for m in SWIFT], classes) for u in units}
            tot = sum(len(v) for v in samples.values())
            label = "n = 16・24（まとめ）" if len(ns) > 1 else f"n = {ns[0]}"
            f1src = "・".join(f"n = {n} {src[('seen', 0, n)]}" for n in ns)
            L += [f"#### {label}：{tot} 件、乱数 0（F1cs の生成：{f1src}）", ""]
            L += mean_table(idx, units, SWIFT, samples)
            L += ["", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
                  diff_row(idx, units, "iii500", "ii500", samples), diff_row(idx, units, "F1", "F1cs", samples), ""]
            if len(ns) == 1:
                n = ns[0]
                f1s = "・".join(f"乱数 {sd} {src[('seen', sd, n)]}" for sd in (0, 1, 2))
                L += seed_mean_table(idx, "seen", n, SWIFT, classes)
                L += ["", f"（F1cs の生成：{f1s}）", ""]

    # 3. per class Recognition
    meth = ["V2", "CS", "ii500", "iii500", "F1", "F1cs"]
    L += ["## 3. クラスごとの Recognition（乱数 0）", "",
          "各クラス 100 枚（全手法がそろった画像）。右の 3 列は差（V2 − ControlSketch、(iii) 500 − (ii) 500、F1 − F1cs）。"
          "最後の 2 行は 14 クラスの平均と、クラス間の標準偏差", ""]
    for n in (16, 24):
        L += [f"### n = {n}", "",
              "| 集合 | クラス | 枚数 | " + " | ".join(NAMES[m] for m in meth) +
              " | V2 − CS | (iii) − (ii) | F1 − F1cs |", "|---|---|---|" + "---|" * (len(meth) + 3)]
        per = defaultdict(list)
        for s, classes in (("seen", SEEN_CLASSES), ("unseen", UNSEEN_CLASSES)):
            for c in classes:
                xs = common(idx, [(s, m, 0, n) for m in meth], [c])
                v = {m: st.mean(float(idx[(s, m, 0, n)][x]["Recognition"]) for x in xs) for m in meth}
                d = [v["V2"] - v["CS"], v["iii500"] - v["ii500"], v["F1"] - v["F1cs"]]
                for m in meth:
                    per[m].append(v[m])
                for i, dv in enumerate(d):
                    per[f"d{i}"].append(dv)
                L.append(f"| {'Seen' if s == 'seen' else 'Unseen'} | {c} | {len(xs)} | " + " | ".join(r3(v[m]) for m in meth)
                         + " | " + " | ".join(sgn(x) for x in d) + " |")
        keys = meth + ["d0", "d1", "d2"]
        L.append("| | 平均（14 クラス） | | " + " | ".join((sgn if k.startswith("d") else r3)(st.mean(per[k])) for k in keys) + " |")
        L.append("| | クラス間の標準偏差 | | " + " | ".join(r3(st.stdev(per[k])) for k in keys) + " |")
        L.append("")
        # flag classes whose difference is more than 2 SD from the mean of the others
        flags = []
        names = [c for c in SEEN_CLASSES + UNSEEN_CLASSES]
        for i, lab in enumerate(["V2 − CS", "(iii) − (ii)", "F1 − F1cs"]):
            vals = per[f"d{i}"]
            for j, c in enumerate(names):
                rest = vals[:j] + vals[j + 1:]
                z = (vals[j] - st.mean(rest)) / st.stdev(rest)
                if abs(z) >= 2:
                    flags.append(f"{lab} の {c}（{sgn(vals[j])}、ほかの 13 クラスの平均 {sgn(st.mean(rest))} から {z:+.1f} 標準偏差）")
        L += ["ほかの 13 クラスから 2 標準偏差以上離れたクラス：" + ("；".join(flags) if flags else "なし"), ""]

    assert not OUT.exists(), OUT
    OUT.write_text("\n".join(L) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
