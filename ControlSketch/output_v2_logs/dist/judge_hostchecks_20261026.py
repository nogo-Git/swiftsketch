"""Judge the 10/26 one-image checks (PosOnly n=16 airplane_3), one per GPU UUID.

Same references and pass rule as judge_hostchecks.py (npalgpu01 RTX A6000, two
runs in dist/ref/): epoch 0 pos_loss = 17.8042 (to 1e-3) and sds_loss within 0.01
of a reference, and for pos_loss, geo_loss_total and sds_loss the median over
100-step windows of |mean_run - mean_ref| / mean|ref| at most twice the
repeat-to-repeat difference of the two reference runs.

Only the inputs and outputs differ: runs come from output_hostcheck_20261026/
(scheduled by output_v2_logs/hostcheck_20261026/scheduler.sh), and the results go
to new files, leaving hostcheck_results.txt / hostcheck_pass.txt / gpu_pool.txt as
they are:
  dist/hostcheck_results_20261026.txt  readable summary
  dist/hostcheck_detail_20261026.tsv   one row per GPU (host, index, model, uuid, result, values)
  dist/hostcheck_pass_20261026.txt     host uuid model (same format as hostcheck_pass.txt)
  dist/gpu_pool_20261026.txt           host uuid (same format as dist_betahi/gpu_pool.txt)
"""

import re
from pathlib import Path

import pandas as pd

from judge_hostchecks import COLUMNS, FACTOR, REFS, RUN, abs_rel

CS = Path("/home/takei/sketch/swiftsketch/ControlSketch")
DIST = CS / "output_v2_logs/dist"
SCHED = CS / "output_v2_logs/hostcheck_20261026"
OUT = CS / "output_hostcheck_20261026"
# Not run, with the reason (see targets.txt).
NOT_RUN = [
    ("npalgpu01", 2, "RTXPRO6000Blackwell", "GPU-3d873382-0cfa-90c0-c232-f7574cd5813d", "除外（sm_120、今の環境の torch が非対応）"),
    ("npalgpu01", 3, "RTXPRO6000Blackwell", "GPU-182ed67e-b513-a555-7786-32adccae4f67", "除外（sm_120、今の環境の torch が非対応）"),
    ("npalgpu03", 0, "A4000", "GPU-ac1e4bab-0c04-767c-6641-6dc5f79cf1fd", "除外（前回不合格）"),
    ("npalgpu07", 2, "A5000", "GPU-eabd64b2-f545-4ff9-ddc9-d588f4f25d8e", "除外（前回不合格）"),
    ("npalgpu05", 0, "QuadroRTX6000", "GPU-aea05017-947c-796b-addc-7de01cf68dcc", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu05", 1, "QuadroRTX6000", "GPU-1ef4982b-911b-b64c-90bb-243a3c91d0ce", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu05", 2, "QuadroRTX6000", "GPU-0c7b5f8c-964c-852e-6b2c-e92a63214b33", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu05", 3, "QuadroRTX6000", "GPU-afc6801e-6f98-2c08-d335-c86f3d4a0ccb", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu06", 0, "RTX2080Ti", "GPU-bd3b4f18-3b18-e586-dd84-258765c46892", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu06", 1, "RTX2080Ti", "GPU-ea830016-bdf5-511c-f9d0-c82f520e48a4", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu06", 2, "QuadroRTX8000", "GPU-08055e96-2f7a-63f7-3972-46d5aad167a9", "未確認（他の人が全 GPU を使用）"),
    ("npalgpu06", 3, "QuadroRTX8000", "GPU-f921110d-23e3-d926-1cd6-2534a6e93f0e", "未確認（他の人が全 GPU を使用）"),
]

# Started but not judged: another user's process took the GPU memory during the
# check (out of memory), and no further attempt is made (instruction of 10/26).
NOT_JUDGED = {
    "npalgpu03_gpu3_A5000_23ec533d": "未確認（メモリの取り合い：2 回ともメモリ不足）",
    "npalgpu08_gpu1_A5000_2b87b0eb": "未確認（メモリの取り合い：1 回目はメモリ不足、2 回目はメモリ不足の後に停止）",
}


def targets():
    for line in (SCHED / "targets.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            host, idx, label, uuid = line.split()
            yield host, int(idx), label, uuid, f"{host}_gpu{idx}_{label}_{uuid[4:12]}"


def latest_done(key):
    """(attempt, log text) of the newest attempt whose log has CHECK_DONE, else the newest log."""
    logs = sorted(SCHED.glob(f"logs/{key}_a*.log"), key=lambda p: int(p.stem.rsplit("_a", 1)[1]))
    for log in reversed(logs):
        text = log.read_text(errors="replace")
        if "\nCHECK_DONE" in text:
            return int(log.stem.rsplit("_a", 1)[1]), text, True
    if logs:
        return int(logs[-1].stem.rsplit("_a", 1)[1]), logs[-1].read_text(errors="replace"), False
    return 0, "", False


def main():
    refs = [pd.read_csv(p) for p in REFS]
    mean_ref = {c: (refs[0][c].to_numpy() + refs[1][c].to_numpy()) / 2 for c in COLUMNS}
    repeat = {c: abs_rel(refs[0][c].to_numpy(), refs[1][c].to_numpy(), mean_ref[c]) for c in COLUMNS}
    limits = {c: FACTOR * repeat[c] for c in COLUMNS}
    lines = ["基準（judge_hostchecks.py と同じ）: npalgpu01 RTX A6000 の 2 回（" + ", ".join(p.stem for p in REFS) + "）の平均",
             "  2 回の差: " + ", ".join(f"{c.split('_')[0]} {repeat[c]:.3f}" for c in COLUMNS),
             "  合格条件: epoch 0 の pos = 17.804、sds の差 < 0.01、かつ基準平均との差がその "
             f"{FACTOR:.0f} 倍以下（" + ", ".join(f"{c.split('_')[0]} ≤ {limits[c]:.3f}" for c in COLUMNS) + "）"]
    header = ["host", "gpu", "model", "uuid", "result", "ep0_pos", "ep0_sds", "pos", "geo", "sds",
              "last200_pos", "seconds", "attempt", "shared_with"]
    rows, passing = [], []
    for host, idx, label, uuid, key in targets():
        attempt, text, done = latest_done(key)
        shared_file = SCHED / f"state/{key}.shared"
        shared = shared_file.read_text().strip(",\n") if shared_file.exists() else ""
        row = dict(host=host, gpu=idx, model=label, uuid=uuid, attempt=attempt, shared_with=shared)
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
        ok = abs(run.pos_loss[0] - 17.804243) < 1e-3 and min(
            abs(run.sds_loss[0] - r.sds_loss[0]) for r in refs) < 0.01
        diffs = {c: abs_rel(run[c].to_numpy(), mean_ref[c], mean_ref[c]) for c in COLUMNS}
        ok = ok and all(diffs[c] <= limits[c] for c in COLUMNS)
        row.update(result="合格" if ok else "不合格", ep0_pos=f"{run.pos_loss[0]:.4f}", ep0_sds=f"{run.sds_loss[0]:.4f}",
                   pos=f"{diffs['pos_loss']:.3f}", geo=f"{diffs['geo_loss_total']:.3f}", sds=f"{diffs['sds_loss']:.3f}",
                   last200_pos=f"{run.pos_loss.iloc[-200:].mean():.3f}")
        rows.append(row)
        if ok:
            passing.append((host, uuid, label))
    for host, idx, label, uuid, reason in NOT_RUN:
        rows.append(dict(host=host, gpu=idx, model=label, uuid=uuid, result=reason))
    rows.sort(key=lambda r: (r["host"], r["gpu"]))
    for r in rows:
        lines.append("  " + "  ".join(str(r.get(c, "")) for c in header))
    (DIST / "hostcheck_results_20261026.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DIST / "hostcheck_detail_20261026.tsv").write_text(
        "\t".join(header) + "\n" + "".join("\t".join(str(r.get(c, "")) for c in header) + "\n" for r in rows),
        encoding="utf-8")
    (DIST / "hostcheck_pass_20261026.txt").write_text("".join(f"{h} {u} {m}\n" for h, u, m in passing), encoding="utf-8")
    (DIST / "gpu_pool_20261026.txt").write_text("".join(f"{h} {u}\n" for h, u, _ in passing), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
