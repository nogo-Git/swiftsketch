"""Task 2 (revised): when do strokes straddle, measured on the svg_logs of the existing V2
teacher runs (every 100 iterations, iterations 0..2000), 1,200 images x n = 16, 24, 32.

Metric: revision 2 of tools/tangle_common.py (plural elements, exclusive straddle), d = 6
(4 and 8 kept in the CSV). svg_iter0 is written after the first optimizer step.

Per stroke that straddles at iteration 2000:
  first_seen  the first saved iteration at which it straddles
  onset       the first saved iteration from which it straddles at every later save

Outputs in outputs/tangle_check/traj_teacher/:
  metrics.csv (per image x n x iteration), onset.csv (per final straddling stroke),
  table_a_by_iter.md, table_onset.md, curve_<n>.png
"""

from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tangle_common  # noqa: E402
from tangle_common import TEACHER, run_dir  # noqa: E402
from tangle_rerun_analyze import curve, trajectory, write_csv  # noqa: E402

tangle_common.EXCLUSIVE = True
OUT = TEACHER.parent / "tangle_check/traj_teacher"
ITERS = list(range(0, 2001, 100))
NS = (16, 24, 32)
CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]
SHOW = (0, 100, 200, 300, 400, 600, 800, 1200, 1600, 2000)
BINS = [("0", lambda t: t == 0), ("100", lambda t: t == 100), ("200", lambda t: t == 200),
        ("300-400", lambda t: 300 <= t <= 400), ("500-1000", lambda t: 500 <= t <= 1000),
        ("1100-2000", lambda t: t >= 1100)]


def job(args):
    cls, s, n = args
    try:
        rows, onset, *_ = trajectory(cls, s, lambda it: run_dir(cls, s, n) / f"svg_logs/svg_iter{it}.svg", ITERS)
    except Exception as e:  # noqa: BLE001
        return None, f"{cls} {s} n={n} {e!r}"
    for r in rows:
        r["n"] = n
    for o in onset:
        o["n"] = n
    return rows, onset


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = [tuple(l.split()[:2]) for l in open(TEACHER / "selection_v2.txt") if l.strip()]
    jobs = [(c, s.replace(".npz", ""), n) for n in NS for c, s in imgs]
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=4)
    rows, onset, errs = [], [], []
    for r, o in res:
        if r is None:
            errs.append(o)
        else:
            rows += r
            onset += o
    write_csv(OUT / "metrics.csv", rows)
    write_csv(OUT / "onset.csv", onset)
    # mean (a) per image by iteration
    md = ["| クラス | n | " + " | ".join(f"反復 {it}" for it in SHOW) + " |",
          "|---|---|" + "---|" * len(SHOW)]
    for cls in CLASSES + ["all"]:
        for n in NS:
            rr = [r for r in rows if r["n"] == n and (cls == "all" or r["cls"] == cls)]
            vals = [np.mean([r["a_d6"] for r in rr if r["iter"] == it]) for it in SHOW]
            md.append(f"| {cls} | {n} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    (OUT / "table_a_by_iter.md").write_text("\n".join(md) + "\n")
    # onset / first_seen bins
    md2 = []
    for key in ("first_seen", "onset"):
        md2 += [f"\n### {key}（反復 2000 で跨っているストロークの割合 %、括弧内は本数）\n",
                "| クラス | n | 本数 | " + " | ".join(b for b, _ in BINS) + " | 400 まで |",
                "|---|---|---|" + "---|" * (len(BINS) + 1)]
        for cls in CLASSES + ["all"]:
            for n in NS:
                oo = [o for o in onset if o["n"] == n and (cls == "all" or o["cls"] == cls)]
                N = max(len(oo), 1)
                cells = [sum(f(o[key]) for o in oo) for _, f in BINS]
                le400 = sum(o[key] <= 400 for o in oo)
                md2.append(f"| {cls} | {n} | {len(oo)} | " +
                           " | ".join(f"{100 * c / N:.0f} ({c})" for c in cells) +
                           f" | {100 * le400 / N:.0f} |")
    (OUT / "table_onset.md").write_text("\n".join(md2) + "\n")
    for n in NS:
        agg = []  # one pseudo-sample per class (its mean); 200 images each, so the mean of
        for cls in CLASSES:  # the class means is the mean over the 1,200 images
            for it in ITERS:
                rr = [r for r in rows if r["n"] == n and r["cls"] == cls and r["iter"] == it]
                agg.append(dict(sample=cls, iter=it, **{k: float(np.mean([r[k] for r in rr]))
                                                       for k in ("a_d6", "b_inst_d6", "b_elem_d6")}))
        curve(agg, ITERS, OUT / f"curve_n{n}.png",
              f"V2 teacher run logs, n={n}, 1,200 images (thin: class means, thick: overall)")
    print(f"errors: {len(errs)} {errs[:3]}")
    print("\n".join(md))
    print("\n".join(md2))


if __name__ == "__main__":
    main()
