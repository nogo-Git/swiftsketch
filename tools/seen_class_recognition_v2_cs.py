#!/usr/bin/env python3
"""Seen の Recognition の差（V2 − ControlSketch、乱数 0、画像ごとの対応あり）を n = 16・24・32 で（ユーザーの 12/15 の依頼）。

既存の画像ごとの値だけから CPU で計算する（GPU は使わない）。tools/per_class_recognition.py・tools/no_lion_report.py と
同じ計算（平均、標準誤差 stdev / sqrt(k)、両側 Wilcoxon の符号順位検定 scipy.stats.wilcoxon）。
  - Seen の 6 クラスごと
  - lion を除いた Seen 500 枚、Seen 600 枚
を、12/10 09:00 の集計と 12/12 21:47 の最終集計の両方の per_image.csv で計算し、値が同じかも確かめる。

入力（読むだけ）：outputs/seen_unseen_large/report_20261210_0900/per_image.csv、report_20261212_2147/per_image.csv
出力（新しいファイル）：outputs/seen_unseen_large/seen_recognition_v2_cs_n16_24_32.md

    /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/seen_class_recognition_v2_cs.py
"""

import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs/seen_unseen_large"
INPUTS = {"12/10 09:00": BASE / "report_20261210_0900/per_image.csv",
          "12/12 21:47": BASE / "report_20261212_2147/per_image.csv"}
OUT = BASE / "seen_recognition_v2_cs_n16_24_32.md"
CLASSES = ["cat", "dog", "fish", "bird", "elephant", "lion"]
NS = (16, 24, 32)


def load(path):
    idx = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["set"] == "seen" and r["method"] in ("V2", "CS") and r["seed"] == "0":
                idx[(r["method"], int(r["n"]))][r["sample"]] = r
    return idx


def diff(idx, n, classes):
    a, b = idx[("V2", n)], idx[("CS", n)]
    xs = sorted(x for x in set(a) & set(b) if a[x]["class"] in classes)
    va = [float(a[x]["Recognition"]) for x in xs]
    vb = [float(b[x]["Recognition"]) for x in xs]
    d = [p - q for p, q in zip(va, vb)]
    p = wilcoxon(d).pvalue if any(v != 0 for v in d) else 1.0
    return len(xs), st.mean(va), st.mean(vb), st.mean(d), st.stdev(d) / math.sqrt(len(d)), p


def fmt(row):
    k, ma, mb, md, se, p = row
    return f"{k} | {ma:.3f} | {mb:.3f} | {md:+.3f} | {se:.3f} | {p:.2g}"


def main():
    assert not OUT.exists(), OUT
    results = {}
    for label, path in INPUTS.items():
        idx = load(path)
        res = {}
        for n in NS:
            for c in CLASSES:
                res[(c, n)] = diff(idx, n, [c])
            res[("Seen 500（lion を除く）", n)] = diff(idx, n, [c for c in CLASSES if c != "lion"])
            res[("Seen 600", n)] = diff(idx, n, CLASSES)
        results[label] = res
    first, last = results["12/10 09:00"], results["12/12 21:47"]
    same = all(fmt(first[k]) == fmt(last[k]) for k in first)
    lines = ["# Seen の Recognition の差（V2 − ControlSketch、乱数 0、画像ごとの対応あり）", "",
             "`tools/seen_class_recognition_v2_cs.py`（CPU、既存の per_image.csv だけから計算）。"
             "差は画像ごとの V2 − ControlSketch の平均、標準誤差（stdev / sqrt(k)）、両側の Wilcoxon の符号順位検定の p。", "",
             f"- 12/10 09:00 の集計と 12/12 21:47 の最終集計で、下の表の値（3 桁・p は 2 桁）が {'すべて同じ' if same else '違うものがある'}", ""]
    for label in INPUTS:
        lines += [f"## {label} の per_image.csv", "",
                  "| 対象 | n | 枚数 | V2 | ControlSketch | 差 | 標準誤差 | p |", "|---|---|---|---|---|---|---|---|"]
        for key in CLASSES + ["Seen 500（lion を除く）", "Seen 600"]:
            for n in NS:
                lines.append(f"| {key} | {n} | {fmt(results[label][(key, n)])} |")
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
