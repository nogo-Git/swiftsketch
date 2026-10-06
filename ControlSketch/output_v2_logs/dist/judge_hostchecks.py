"""Judge each host's one-image check (PosOnly n=16 airplane_3) against npalgpu01.

SDS runs are not bitwise reproducible even on one GPU: on npalgpu01's A6000 two
runs of this job differ by 0.123 (pos) / 0.047 (sds) in the measure below. So a
host passes when
  * epoch 0 is the same start: pos_loss = 17.8042 (to 1e-3), and sds_loss within
    0.01 of npalgpu01's (it depends on the GPU model in the 3rd decimal), and
  * for pos_loss, geo_loss_total and sds_loss, the median over 100-step windows
    of |mean_host - mean_ref| / mean|ref|, ref being the average of the two
    npalgpu01 runs, is at most twice the same measure between those two runs
    (their repeat-to-repeat difference).
Writes dist/hostcheck_results.txt and prints it; the list of passing GPUs goes to
dist/hostcheck_pass.txt (host uuid model).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

CS = Path("/home/takei/sketch/swiftsketch/ControlSketch")
DIST = CS / "output_v2_logs/dist"
REFS = sorted((DIST / "ref").glob("npalgpu01_*PosOnly_airplane_3.csv"))
RUN = "output_v2_ablate/PosOnly_n16_s0/airplane/airplane_3/airplane_3_16_strokes_PosOnly_n16_s0/loss_history.csv"
COLUMNS = ("pos_loss", "geo_loss_total", "sds_loss")
FACTOR = 2.0


def windowed(x, y, width=100):
    out = []
    for s in range(0, len(x) - 1, width):
        out.append(abs(x[s:s + width].mean() - y[s:s + width].mean())
                   / (np.abs(y[s:s + width]).mean() + 1e-12))
    return float(np.median(out))


def abs_rel(x, y, scale, width=100):
    """Median over 100-step windows of |mean x - mean y| / mean|scale|."""
    out = []
    for s in range(0, len(x) - 1, width):
        out.append(abs(x[s:s + width].mean() - y[s:s + width].mean())
                   / (np.abs(scale[s:s + width]).mean() + 1e-12))
    return float(np.median(out))


def candidates():
    """(label, host, uuid, model, loss_history path, log path)."""
    out = []
    for log in sorted((CS / "output_v2_logs/hostcheck").glob("*.log")):
        m = re.match(r"(npalgpu\d+)_(\w+?)_gpu(GPU-[0-9a-f-]+)\.log", log.name)
        if m:
            host, label, uuid = m.groups()
            out.append((f"{host} {label}", host, uuid, label,
                        CS / f"output_hostcheck/{host}_{label}" / RUN, log))
    for label, uuid in (("a6000", "GPU-c36a89ce-393c-5c0f-0ffb-3d83def19b01"),
                        ("a4000", "GPU-86a93892-0ccb-5c40-b0f1-86b997ef328a")):
        base = CS / f"output_hostcheck_npalgpu02/{label}"
        out.append((f"npalgpu02 {label.upper()}", "npalgpu02", uuid, label.upper(), base / RUN,
                    next((base / "output_v2_logs").glob("phase8_gpu*.log"), None)))
    return out


def main():
    refs = [pd.read_csv(p) for p in REFS]
    mean_ref = {c: (refs[0][c].to_numpy() + refs[1][c].to_numpy()) / 2 for c in COLUMNS}
    repeat = {c: abs_rel(refs[0][c].to_numpy(), refs[1][c].to_numpy(), mean_ref[c]) for c in COLUMNS}
    limits = {c: FACTOR * repeat[c] for c in COLUMNS}
    lines = ["基準: npalgpu01 RTX A6000 の 2 回（" + ", ".join(p.stem for p in REFS) + "）の平均",
             "  npalgpu01 で 2 回走らせた差（100 反復窓の平均の相対差の中央値）: "
             + ", ".join(f"{c.split('_')[0]} {repeat[c]:.3f}" for c in COLUMNS),
             "  合格条件: epoch 0 の pos = 17.804、sds の差 < 0.01（初期配置と最初の SDS が同じ）、"
             f"かつ基準平均との差がその {FACTOR:.0f} 倍以下（"
             + ", ".join(f"{c.split('_')[0]} ≤ {limits[c]:.3f}" for c in COLUMNS) + "）"]
    passing = []
    for label, host, uuid, model, path, log in candidates():
        if not path.is_file():
            status = "実行中" if log and "CHECK_FAILED" not in log.read_text(errors="replace") else "失敗"
            lines.append(f"  {label:26s} {status}（loss_history.csv なし）")
            continue
        run = pd.read_csv(path)
        if len(run) != len(refs[0]):
            lines.append(f"  {label:26s} 不合格: 反復数 {len(run)}")
            continue
        ok = abs(run.pos_loss[0] - 17.804243) < 1e-3 and min(
            abs(run.sds_loss[0] - r.sds_loss[0]) for r in refs) < 0.01
        diffs = {c: abs_rel(run[c].to_numpy(), mean_ref[c], mean_ref[c]) for c in COLUMNS}
        ok = ok and all(diffs[c] <= limits[c] for c in COLUMNS)
        lines.append(f"  {label:26s} {'合格' if ok else '不合格'}  ep0 pos {run.pos_loss[0]:.4f} sds {run.sds_loss[0]:.4f}  "
                     + "  ".join(f"{c.split('_')[0]} {v:.3f}" for c, v in diffs.items())
                     + f"  最後の200反復 pos 平均 {run.pos_loss.iloc[-200:].mean():.3f}")
        if ok:
            passing.append(f"{host} {uuid} {model}")
    (DIST / "hostcheck_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DIST / "hostcheck_pass.txt").write_text("\n".join(passing) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
