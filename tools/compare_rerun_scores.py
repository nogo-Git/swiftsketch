"""Line up F4 / Coverage / Recognition across runs, with paired differences.

Usage: python tools/compare_rerun_scores.py LABEL=PREFIX:TAG ...
PREFIX names outputs/analysis/{PREFIX}_eval and {PREFIX}_edge_prf.csv; the
first argument is the baseline for the paired differences.
"""
import csv, sys, statistics as st
from pathlib import Path
A = Path("/home/takei/sketch/swiftsketch/outputs/analysis")
def load(spec):
    prefix, tag = spec.split(":")
    out = {}
    for r in csv.DictReader(open(A / f"{prefix}_eval/{tag}_scores.csv")):
        out[r["sample_id"]] = {"cov": float(r["coverage"]), "rec": float(r["recognition_score"])}
    for r in csv.DictReader(open(A / f"{prefix}_edge_prf.csv")):
        if r["condition"] == tag and float(r["sigma"]) == 4.0 and r["sample_id"] in out:
            out[r["sample_id"]]["F4"] = float(r["f_score"])
    return out
specs = [a.split("=", 1) for a in sys.argv[1:]]
data = [(label, load(spec)) for label, spec in specs]
base_label, base = data[0]
print(f"{'':28s} {'n':>3s} {'F4':>7s} {'Coverage':>9s} {'Recog':>7s}   paired Δ vs {base_label} (mean ± se)")
for label, d in data:
    keys = sorted(set(d) & set(base))
    m = {k: st.mean(d[i][k] for i in keys) for k in ("F4", "cov", "rec")}
    line = f"{label:28s} {len(keys):3d} {m['F4']:7.3f} {m['cov']:9.3f} {m['rec']:7.3f}"
    if d is not base:
        for k in ("F4", "cov", "rec"):
            diffs = [d[i][k] - base[i][k] for i in keys]
            line += f"  {k} {st.mean(diffs):+.3f}±{st.stdev(diffs)/len(diffs)**0.5:.3f}"
    print(line)
