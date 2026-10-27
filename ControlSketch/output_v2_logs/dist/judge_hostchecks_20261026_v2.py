"""Re-judge the 10/26 one-image checks with a criterion built from same-GPU repeats.

The 10/26 criterion (judge_hostchecks_20261026.py, twice the difference of the two
npalgpu01 reference runs) failed the reference GPU itself, so the limit is rebuilt
from runs made only for that purpose (hostcheck_repeat_20261026/scheduler.sh): the
same check REPEATS times, one after another, on one A6000 and one A5000.

  repeat difference  for every pair of finished repeats on the same GPU, the same
                     measure as before, abs_rel(run_a, run_b, (run_a + run_b) / 2)
                     (median over 100-step windows of |mean a - mean b| / mean|ab|)
  new limit          per column (pos, geo, sds), the largest repeat difference over
                     all pairs of both GPUs
  judged quantity    unchanged: abs_rel(run, mean_ref, mean_ref) against the mean of
                     the two npalgpu01 reference runs, plus the same epoch-0 check

The 13 checks recorded so far (and later ones) are judged again from their
loss_history.csv; nothing is rerun. The _20261026 files are left as they are; the
results go to new files:
  dist/hostcheck_repeat_20261026.tsv      every repeat pair and its differences
  dist/hostcheck_results_20261026_v2.txt  readable summary with the new limits
  dist/hostcheck_detail_20261026_v2.tsv   one row per GPU
  dist/hostcheck_pass_20261026_v2.txt     host uuid model
  dist/gpu_pool_20261026_v2.txt           host uuid
Nothing is written until every target of the repeat scheduler has REPEATS runs.
"""

import itertools
import re
import sys
from pathlib import Path

import pandas as pd

from judge_hostchecks import COLUMNS, REFS, RUN, abs_rel
from judge_hostchecks_20261026 import NOT_JUDGED, NOT_RUN, OUT, SCHED, latest_done, targets

CS = Path("/home/takei/sketch/swiftsketch/ControlSketch")
DIST = CS / "output_v2_logs/dist"
REP = CS / "output_v2_logs/hostcheck_repeat_20261026"
REP_OUT = CS / "output_hostcheck_repeat_20261026"
REPEATS = 4
SHORT = {"pos_loss": "pos", "geo_loss_total": "geo", "sds_loss": "sds"}


def repeat_runs():
    """{key: [(r, DataFrame, shared)]} for the finished repeats."""
    runs = {}
    for line in (REP / "targets.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        host, idx, label, uuid = line.split()
        key = f"{host}_gpu{idx}_{label}_{uuid[4:12]}"
        runs[key] = []
        for log in sorted(REP.glob(f"logs/{key}_r*.log"), key=lambda p: int(p.stem.rsplit("_r", 1)[1])):
            r = int(log.stem.rsplit("_r", 1)[1])
            path = REP_OUT / f"{key}_r{r}" / RUN
            if "\nCHECK_DONE" in log.read_text(errors="replace") and path.is_file():
                shared = (REP / f"state/{key}_r{r}.shared")
                runs[key].append((r, pd.read_csv(path), shared.read_text().strip(",\n") if shared.exists() else ""))
    return runs


def main():
    runs = repeat_runs()
    if any(len(v) < REPEATS for v in runs.values()):
        print("repeats not finished: " + ", ".join(f"{k} {len(v)}/{REPEATS}" for k, v in runs.items()))
        return 1
    pair_rows = []
    for key, rs in runs.items():
        for (ra, a, sa), (rb, b, sb) in itertools.combinations(rs, 2):
            row = {"gpu": key, "pair": f"r{ra}-r{rb}", "shared": ",".join(x for x in (sa, sb) if x)}
            for c in COLUMNS:
                x, y = a[c].to_numpy(), b[c].to_numpy()
                row[SHORT[c]] = abs_rel(x, y, (x + y) / 2)
            pair_rows.append(row)
    pairs = pd.DataFrame(pair_rows)
    limits = {c: float(pairs[SHORT[c]].max()) for c in COLUMNS}
    pairs.to_csv(DIST / "hostcheck_repeat_20261026.tsv", sep="\t", index=False, float_format="%.4f")

    refs = [pd.read_csv(p) for p in REFS]
    mean_ref = {c: (refs[0][c].to_numpy() + refs[1][c].to_numpy()) / 2 for c in COLUMNS}

    def judge(run):
        ep0 = abs(run.pos_loss[0] - 17.804243) < 1e-3 and min(abs(run.sds_loss[0] - r.sds_loss[0]) for r in refs) < 0.01
        diffs = {c: abs_rel(run[c].to_numpy(), mean_ref[c], mean_ref[c]) for c in COLUMNS}
        failed = [SHORT[c] for c in COLUMNS if diffs[c] > limits[c]]
        return ep0, diffs, failed

    lines = ["新しい基準: 同じ GPU での繰り返し（" + ", ".join(f"{k} {len(v)} 回" for k, v in runs.items())
             + "）の全組の差の最大値",
             "  " + ", ".join(f"{SHORT[c]} ≤ {limits[c]:.3f}" for c in COLUMNS)
             + "（判定する量と epoch 0 の条件は前回と同じ。基準平均は npalgpu01 A6000 の 2 回）",
             "繰り返しの各回と基準平均との差（参考）:"]
    for key, rs in runs.items():
        for r, run, shared in rs:
            ep0, diffs, failed = judge(run)
            lines.append(f"  {key} r{r}  " + "  ".join(f"{SHORT[c]} {diffs[c]:.3f}" for c in COLUMNS)
                         + ("" if ep0 else "  epoch0 不一致") + (f"  shared={shared}" if shared else ""))
    header = ["host", "gpu", "model", "uuid", "result", "failed", "ep0_pos", "ep0_sds", "pos", "geo", "sds",
              "seconds", "attempt", "shared_with"]
    rows, passing = [], []
    for host, idx, label, uuid, key in targets():
        attempt, text, done = latest_done(key)
        shared_file = SCHED / f"state/{key}.shared"
        row = dict(host=host, gpu=idx, model=label, uuid=uuid, attempt=attempt,
                   shared_with=shared_file.read_text().strip(",\n") if shared_file.exists() else "")
        path = OUT / f"{key}_a{attempt}" / RUN
        if key in NOT_JUDGED and not done:
            row["result"] = NOT_JUDGED[key]
            rows.append(row)
            continue
        if not done or not path.is_file():
            row["result"] = "未実施" if attempt == 0 else ("実行中" if "CHECK_FAILED" not in text else "失敗")
            rows.append(row)
            continue
        m = re.search(r"^DONE  PosOnly_n16_s0 airplane/airplane_3 (\d+)s", text, re.M)
        row["seconds"] = int(m.group(1)) if m else ""
        run = pd.read_csv(path)
        if len(run) != len(refs[0]):
            row["result"] = f"不合格（反復数 {len(run)}）"
            rows.append(row)
            continue
        ep0, diffs, failed = judge(run)
        ok = ep0 and not failed
        row.update(result="合格" if ok else "不合格", failed=",".join(failed + ([] if ep0 else ["epoch0"])),
                   ep0_pos=f"{run.pos_loss[0]:.4f}", ep0_sds=f"{run.sds_loss[0]:.4f}",
                   **{SHORT[c]: f"{diffs[c]:.3f}" for c in COLUMNS})
        rows.append(row)
        if ok:
            passing.append((host, uuid, label))
    for host, idx, label, uuid, reason in NOT_RUN:
        rows.append(dict(host=host, gpu=idx, model=label, uuid=uuid, result=reason))
    rows.sort(key=lambda r: (r["host"], r["gpu"]))
    for r in rows:
        lines.append("  " + "  ".join(str(r.get(c, "")) for c in header))
    (DIST / "hostcheck_results_20261026_v2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DIST / "hostcheck_detail_20261026_v2.tsv").write_text(
        "\t".join(header) + "\n" + "".join("\t".join(str(r.get(c, "")) for c in header) + "\n" for r in rows),
        encoding="utf-8")
    (DIST / "hostcheck_pass_20261026_v2.txt").write_text("".join(f"{h} {u} {m}\n" for h, u, m in passing), encoding="utf-8")
    (DIST / "gpu_pool_20261026_v2.txt").write_text("".join(f"{h} {u}\n" for h, u, _ in passing), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
