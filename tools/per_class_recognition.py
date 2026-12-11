#!/usr/bin/env python3
"""Per-class Recognition differences (the user's request of 12/11), on the CPU from existing per-image scores only
(same inputs as tools/no_lion_report.py). Seed 0. Paired per image: mean, standard error (stdev / sqrt(k)),
two-sided Wilcoxon signed-rank p (scipy.stats.wilcoxon). Output (new): outputs/seen_unseen_large/per_class_recognition.csv

    /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/per_class_recognition.py
"""

import csv
import math
import statistics as st
import sys
from pathlib import Path

from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from no_lion_report import NAMES, REPO, SEEN_CLASSES, UNSEEN_CLASSES, common, load  # noqa: E402

OUT = REPO / "outputs/seen_unseen_large/per_class_recognition.csv"
PAIRS = [("V2", "CS"), ("iii500", "ii500"), ("F1", "F1cs")]


def r(v, d=3):
    return f"{v:.{d}f}"


def main():
    idx, src = load()
    rows = []
    for a, b in PAIRS:
        for s, classes in (("seen", SEEN_CLASSES), ("unseen", UNSEEN_CLASSES)):
            for c in classes:
                for n in (16, 24):
                    xs = common(idx, [(s, a, 0, n), (s, b, 0, n)], [c])
                    va = [float(idx[(s, a, 0, n)][x]["Recognition"]) for x in xs]
                    vb = [float(idx[(s, b, 0, n)][x]["Recognition"]) for x in xs]
                    d = [p - q for p, q in zip(va, vb)]
                    p = wilcoxon(d).pvalue if any(v != 0 for v in d) else 1.0
                    rows.append([f"{NAMES[a]} - {NAMES[b]}", c, s, n, len(xs), r(st.mean(va)), r(st.mean(vb)),
                                 f"{st.mean(d):+.3f}", r(st.stdev(d) / math.sqrt(len(d))), f"{p:.2g}",
                                 src[(s, 0, n)] if "F1cs" in (a, b) else ""])
    assert not OUT.exists(), OUT
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "class", "seen_or_unseen", "n", "images", "mean_A", "mean_B", "diff_A_minus_B",
                    "se", "wilcoxon_p", "F1cs_generation"])
        w.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    main()
