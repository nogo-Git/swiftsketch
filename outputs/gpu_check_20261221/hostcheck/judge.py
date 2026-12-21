"""Judge the 12/21 one-image checks (after the npalgpu01 / npalgpu06 GPU swap) with the 10/27 criterion
(ControlSketch/output_v2_logs/dist/judge_hostchecks_20261026_v3.py), unchanged:

  stage 1  initial placement and iteration 0 against the median of the 24 finished runs of 10/26-27
           (not of the new runs): parts / retention / retained parts / Q exact, length and distance
           within INIT_TOL px, iteration-0 losses and gradients within ITER0_REL; sds at iteration 0
           within SDS0_TOL of a reference run
  stage 2  abs_rel of pos / geo / sds against the mean of the two npalgpu01 reference runs:
           pos, geo <= MARGIN x base; sds fails only above SDS_FAR x MARGIN x base
           (base = the largest same-GPU repeat difference, dist/hostcheck_repeat_20261026.tsv)

Only reads the 10/26 files; writes OUT/judge.tsv and OUT/judge.txt.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DIST = Path("/home/takei/sketch/swiftsketch/ControlSketch/output_v2_logs/dist")
sys.path.insert(0, str(DIST))
import judge_hostchecks_20261026_v3 as v3  # noqa: E402
from judge_hostchecks import COLUMNS, REFS, RUN, abs_rel  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    pairs = pd.read_csv(DIST / "hostcheck_repeat_20261026.tsv", sep="\t")
    base = {c: float(pairs[v3.SHORT[c]].max()) for c in COLUMNS}
    refs = [pd.read_csv(p) for p in REFS]
    mean_ref = {c: (refs[0][c].to_numpy() + refs[1][c].to_numpy()) / 2 for c in COLUMNS}
    old = {k: r for k, p in v3.all_runs().items() if (r := v3.stage1_record(p)) is not None}
    exact = ("parts", "retention", "retained", "Q")
    mode = {c: pd.Series([r[c] for r in old.values()]).mode()[0] for c in exact}
    median = {c: np.median(np.stack([r[c] for r in old.values()]), axis=0) for c in ("length", "distance")}
    scalar = v3.ITER0["loss"] + v3.ITER0["grad"]
    med = {c: float(np.median([r[c] for r in old.values()])) for c in scalar}

    rows = []
    for log in sorted((OUT / "logs").glob("*.log")):
        if log.name.endswith(".runner.out"):
            continue
        key = log.stem
        text = log.read_text(errors="replace")
        row = {"key": key}
        run_dir = OUT / "runs" / key / Path(RUN).parent
        rec = v3.stage1_record(run_dir) if "CHECK_DONE" in text else None
        if rec is None:
            row["result"] = "SHARED_STOPPED" if "SHARED_STOPPED" in text else ("失敗" if "END" in text else "実行中")
            rows.append(row)
            continue
        bad = [c for c in exact if rec[c] != mode[c]]
        for c in ("length", "distance"):
            if rec[c].shape != median[c].shape or float(np.abs(rec[c] - median[c]).max()) > v3.INIT_TOL:
                bad.append(c)
        for c in scalar:
            dev = abs(rec[c] - med[c]) / abs(med[c]) if med[c] else abs(rec[c])
            if dev > v3.ITER0_REL:
                bad.append(c)
        run = pd.read_csv(OUT / "runs" / key / RUN)
        sds0_ok = min(abs(run.sds_loss[0] - r.sds_loss[0]) for r in refs) < v3.SDS0_TOL
        pre = bad + ([] if sds0_ok else ["sds0"])
        diffs = {c: abs_rel(run[c].to_numpy(), mean_ref[c], mean_ref[c]) for c in COLUMNS}

        def verdict(factor):
            f = [v3.SHORT[c] for c in ("pos_loss", "geo_loss_total") if diffs[c] > factor * base[c]]
            return f + (["sds"] if diffs["sds_loss"] > v3.SDS_FAR * factor * base["sds_loss"] else [])

        failed, failed_nm = pre + verdict(v3.MARGIN), pre + verdict(1.0)
        m = re.search(r"^DONE  PosOnly_n16_s0 airplane/airplane_3 (\d+)s", text, re.M)
        row.update(result="合格" if not failed else "不合格", failed=",".join(failed),
                   result_no_margin="合格" if not failed_nm else "不合格",
                   stage1="一致" if not bad else "不一致:" + ",".join(bad), sds0=f"{run.sds_loss[0]:.4f}",
                   seconds=m.group(1) if m else "", **{v3.SHORT[c]: f"{diffs[c]:.3f}" for c in COLUMNS})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "judge.tsv", sep="\t", index=False)
    lim = (f"基準（10/27 の v3 と同じ）: pos ≤ {v3.MARGIN * base['pos_loss']:.3f}, geo ≤ "
           f"{v3.MARGIN * base['geo_loss_total']:.3f}, sds ≤ {v3.SDS_FAR * v3.MARGIN * base['sds_loss']:.3f}; "
           f"1 段目は 10/26〜27 の {len(old)} 回の中央値と比べる")
    (OUT / "judge.txt").write_text(lim + "\n" + df.to_string(index=False) + "\n")
    print(lim)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
