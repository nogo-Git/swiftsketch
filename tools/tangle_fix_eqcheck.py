"""Equivalence check of ControlSketch/object_sketching_table_v2_tangle.py with its defaults
(--cov_mode v2 --init_orient 0) against object_sketching_table_v2.py (V2), same GPU, same
image, --num_iter 20 (run by run_tangle_fix.sh eqcheck).

  initial control points  orig: tools/tangle_diag_run.py record P[0] (the points before the
                          first update); wrapper: tangle_info.json initial_control_points.
                          Must be identical.
  iteration-0 losses      loss_history.csv row epoch 0: pos_loss, cov_loss, geo_loss_total
                          must agree within 1e-6 (relative); sds_loss within 0.096, the
                          tolerance of the one-image GPU check (output_v2_logs/dist/notes.txt).
Writes <E>/eqcheck.json and <E>/RESULT (PASS or FAIL).
Usage: python tools/tangle_fix_eqcheck.py E SAMPLE
"""

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

SDS_TOL = 0.096
REL_TOL = 1e-6


def row0(run):
    with open(run / "loss_history.csv") as f:
        r = next(csv.DictReader(f))
    return {k: float(v) for k, v in r.items()}


def main():
    E, sample = Path(sys.argv[1]), sys.argv[2]
    orig = Path(glob.glob(str(E / "orig" / sample / "*"))[0])
    wrap = Path(glob.glob(str(E / "wrap" / sample / "*"))[0])
    p_orig = np.load(E / "orig_diag.npz")["P"][0]
    p_wrap = np.array(json.loads((wrap / "tangle_info.json").read_text())["initial_control_points"])
    a, b = row0(orig), row0(wrap)
    res = {"initial_points_max_abs_diff": float(np.abs(p_orig - p_wrap).max()),
           "initial_points_shape": list(p_orig.shape)}
    ok = res["initial_points_max_abs_diff"] == 0.0
    for k in ("pos_loss", "cov_loss", "geo_loss_total"):
        d = abs(a[k] - b[k]) / max(abs(a[k]), 1e-12)
        res[f"{k}_rel_diff"] = d
        res[k] = [a[k], b[k]]
        ok &= d <= REL_TOL
    res["sds_loss"] = [a["sds_loss"], b["sds_loss"]]
    res["sds_abs_diff"] = abs(a["sds_loss"] - b["sds_loss"])
    ok &= res["sds_abs_diff"] <= SDS_TOL
    res["result"] = "PASS" if ok else "FAIL"
    (E / "eqcheck.json").write_text(json.dumps(res, indent=1))
    (E / "RESULT").write_text(res["result"] + "\n")
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
