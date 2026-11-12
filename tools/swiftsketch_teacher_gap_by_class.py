"""Recognition and top-1 per class on the 120 images of the optimization comparison
(outputs/opt_compare/selection.txt, 6 classes x 20, seed 0): the optimization (V2,
ControlSketch) and SwiftSketch (ii) / (iii), from the existing results only (no GPU).

    Recognition  outputs/swiftsketch_eval/final/summary/per_image.csv (w5; V2 / CS: set opt120,
                 (ii) / (iii): set heldout, seed 0, the 120 samples)
    top-1        the 300-class CLIP probabilities of outputs/swiftsketch_eval/recognition_full/
                 probs/<method>_s0_n<n>.npz: the right class is the first

Per class and n: the 4 means, V2 - CS, (iii) - (ii), (iii) - V2, (ii) - CS. For all 6 classes,
without lion (5) and without lion and bird (4): the mean of V2 - CS and (iii) - (ii) per image
and the Wilcoxon signed-rank p (paired by image; 1.0 when every difference is 0).

Writes OUT/{per_image.csv, by_class.csv, groups.csv, report.md}.

Usage: python tools/swiftsketch_teacher_gap_by_class.py
"""

import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "outputs/swiftsketch_eval"
OUT = EVAL / "teacher_gap_by_class"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
CLASSES = ("bird", "cat", "dog", "elephant", "fish", "lion")
NS = (16, 24, 32)
METHODS = (("V2", "V2", "opt120"), ("CS", "CS", "opt120"), ("ii", "cond_ii", "heldout"), ("iii", "cond_iii", "heldout"))
GROUPS = (("6 クラス", CLASSES), ("lion を除く 5 クラス", tuple(c for c in CLASSES if c != "lion")),
          ("lion と bird を除く 4 クラス", tuple(c for c in CLASSES if c not in ("lion", "bird"))))
PAIRS = (("V2 − CS", "V2", "CS"), ("(iii) − (ii)", "iii", "ii"))
NAMES = {"V2": "V2", "CS": "ControlSketch", "ii": "(ii)", "iii": "(iii)"}


def samples():
    return [(line.split()[0], Path(line.split()[1]).stem) for line in SELECTION.read_text().splitlines() if line.strip()]


def values():
    """{(metric, method, n, sample): value}"""
    chosen = {s for _, s in samples()}
    out = {}
    with (EVAL / "final/summary/per_image.csv").open() as f:
        for r in csv.DictReader(f):
            for key, method, image_set in METHODS:
                if (r["method"], r["set"], r["seed"], r["width"]) == (method, image_set, "0", "w5") and r["sample"] in chosen:
                    out[("Recognition", key, int(r["n"]), r["sample"])] = float(r["Recognition"])
    classes = json.loads((EVAL / "recognition_full/classes.json").read_text())
    for key, method, _ in METHODS:
        for n in NS:
            d = np.load(EVAL / f"recognition_full/probs/{method}_s0_n{n}.npz")
            right = np.array([classes.index(c) for c in d["cls"]])
            top1 = d["prob"].argmax(1) == right
            for s, t in zip(d["sample"], top1):
                if s in chosen:
                    out[("top-1", key, n, str(s))] = float(t)
    for metric in ("Recognition", "top-1"):
        for key, _, _ in METHODS:
            for n in NS:
                missing = [s for _, s in samples() if (metric, key, n, s) not in out]
                if missing:
                    raise SystemExit(f"{metric} {key} n{n}: {len(missing)} of 120 missing, e.g. {missing[:3]}")
    return out


def p_of(diffs):
    return wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = samples()
    v = values()
    with (OUT / "per_image.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "n", "class", "sample", *[NAMES[k] for k, _, _ in METHODS]])
        for metric in ("Recognition", "top-1"):
            for n in NS:
                for c, s in rows:
                    w.writerow([metric, n, c, s, *[v[(metric, k, n, s)] for k, _, _ in METHODS]])

    lines = ["# クラスごとの Recognition と top-1：最適化（V2・ControlSketch）と SwiftSketch（(ii)・(iii)）", "",
             "最適化との比較の 120 枚（outputs/opt_compare/selection.txt、各クラス 20 枚）、乱数 0、太さ 5.0。"
             "Recognition は final/summary/per_image.csv、top-1 は recognition_full の 300 クラスの確率で正解が 1 位の割合。"
             "差は 1 枚ごとの差の平均、p は Wilcoxon の符号順位検定（画像で対応）。", ""]
    by_class, groups = [], []
    for metric in ("Recognition", "top-1"):
        lines += [f"## {metric}", ""]
        for n in NS:
            lines += [f"### n = {n}", "", "| クラス | V2 | ControlSketch | (iii) | (ii) | V2 − CS | (iii) − (ii) | (iii) − V2 | (ii) − CS |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for c in CLASSES + ("全体",):
                ss = [s for cc, s in rows if c in ("全体", cc)]
                m = {k: st.mean(v[(metric, k, n, s)] for s in ss) for k, _, _ in METHODS}
                d = {"V2 − CS": m["V2"] - m["CS"], "(iii) − (ii)": m["iii"] - m["ii"],
                     "(iii) − V2": m["iii"] - m["V2"], "(ii) − CS": m["ii"] - m["CS"]}
                by_class.append({"metric": metric, "n": n, "class": c, "images": len(ss),
                                 **{NAMES[k]: m[k] for k in m}, **d})
                lines.append(f"| {c} | {m['V2']:.3f} | {m['CS']:.3f} | {m['iii']:.3f} | {m['ii']:.3f} | "
                             + " | ".join(f"{x:+.3f}" for x in d.values()) + " |")
            lines.append("")
        lines += [f"### {metric}：クラスの組ごとの差", "", "| 組 | 枚数 | n | V2 − CS | p | (iii) − (ii) | p |", "|---|---|---|---|---|---|---|"]
        for name, cs in GROUPS:
            ss = [s for c, s in rows if c in cs]
            for n in NS:
                cells, row = [], {"metric": metric, "group": name, "images": len(ss), "n": n}
                for label, a, b in PAIRS:
                    diffs = [v[(metric, a, n, s)] - v[(metric, b, n, s)] for s in ss]
                    row[label], row[f"p {label}"] = st.mean(diffs), p_of(diffs)
                    cells.append(f"{row[label]:+.3f} | {row[f'p {label}']:.2g}")
                groups.append(row)
                lines.append(f"| {name} | {len(ss)} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    for path, data in (("by_class.csv", by_class), ("groups.csv", groups)):
        with (OUT / path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
