"""Judge the 10/26 one-image checks in two stages (instruction of 10/27).

Stage 1, the deterministic part. Everything before the first SDS step depends only
on the input, SAM3 and diffvg's forward pass and the geometry gradient, so it
should be the same on every GPU. Compared with the median over all finished runs
(the one-image checks and the same-GPU repeats):

  initial placement  semantic_stroke_analysis.csv at step 0: the part of every
                     stroke (exact), its length and its mean distance to the part
                     (|diff| <= INIT_TOL px), retention_4px (exact); meta.json
                     Q and the retained parts with their weights (exact)
  iteration 0        pos_loss and geo_loss_total of loss_history.csv, g_geo,
                     g_pos, precision, recall, edge_w_sum, edge_nnz of
                     grad_log.csv (relative difference <= ITER0_REL)

The first SDS value (sds_loss, g_sds at iteration 0) is not part of it: it goes
through the diffusion model and differs between GPU models and hosts (10/26:
-0.5966 to -0.5949; the same on every repeat of one GPU), so it keeps the earlier
check, within SDS0_TOL of a reference run.

Stage 2, the final losses. The base is the largest repeat difference over every
pair of finished repeats on 03/2 A6000 and 07/1 A5000 (dist/hostcheck_repeat_
20261026.tsv, made by judge_hostchecks_20261026_v2.py from the same runs). The
judged quantity is unchanged: abs_rel(run, mean_ref, mean_ref) against the mean
of the two npalgpu01 reference runs.

  pos, geo  fail above MARGIN x base
  sds       fails only far above: above SDS_FAR x MARGIN x base

The table also gives the verdict without the margin (1.0 x base, sds at
SDS_FAR x base) and lists the GPUs whose verdict differs between the two.

Writes new files only (the _20261026 and _v2 files are left as they are):
  dist/hostcheck_determinism_20261026_v3.tsv  stage 1 per run
  dist/hostcheck_results_20261026_v3.txt      readable summary
  dist/hostcheck_detail_20261026_v3.tsv       one row per GPU
  dist/hostcheck_pass_20261026_v3.txt         host uuid model
  dist/gpu_pool_20261026_v3.txt               host uuid
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from judge_hostchecks import COLUMNS, REFS, RUN, abs_rel
from judge_hostchecks_20261026 import NOT_JUDGED, NOT_RUN, OUT, SCHED, latest_done, targets
from judge_hostchecks_20261026_v2 import REP, REP_OUT, SHORT

DIST = Path(__file__).resolve().parent
INIT_TOL = 1e-3
ITER0_REL = 1e-5
SDS0_TOL = 0.01
MARGIN = 1.5
SDS_FAR = 2.0
ITER0 = {"loss": ("pos_loss", "geo_loss_total"),
         "grad": ("g_geo", "g_pos", "precision", "recall", "edge_w_sum", "edge_nnz")}

# Started but not judged, added on 10/27: 07/0 ran out of memory both times while
# another user's process held most of the GPU (as 03/3 and 08/1).
NOT_JUDGED_V3 = dict(NOT_JUDGED, **{
    "npalgpu07_gpu0_A5000_a3e6b0c3": "未確認（メモリの取り合い：2 回ともメモリ不足）",
})


def stage1_record(run_dir):
    """Deterministic quantities of one run, or None when the run did not finish."""
    lh_path = run_dir / "loss_history.csv"
    if not lh_path.is_file():
        return None
    lh = pd.read_csv(lh_path)
    gl = pd.read_csv(run_dir / "grad_log.csv")
    sa = pd.read_csv(run_dir / "semantic_stroke_analysis.csv")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    s0 = sa[sa.step == 0]
    record = {
        "parts": "|".join(s0.assigned_part_name),
        "retention": "|".join(f"{v:g}" for v in s0.retention_4px),
        "retained": json.dumps([(p["name"], p["weight"]) for p in meta["sam_retained_parts"]]),
        "Q": meta["Q"],
        "length": s0.initial_length_px.to_numpy(),
        "distance": s0.part_distance_mean_px.to_numpy(),
        "sds_loss0": float(lh.sds_loss[0]),
        "g_sds0": float(gl.g_sds[0]),
    }
    record.update({c: float(lh[c][0]) for c in ITER0["loss"]})
    record.update({c: float(gl[c][0]) for c in ITER0["grad"]})
    return record


def all_runs():
    """{label: run directory} of every finished check and repeat."""
    runs = {}
    for _, _, _, _, key in targets():
        attempt, _, done = latest_done(key)
        if done:
            runs[f"{key}_a{attempt}"] = OUT / f"{key}_a{attempt}" / Path(RUN).parent
    for path in sorted(REP_OUT.glob(f"*_r*/{Path(RUN).parent}")):
        label = path.relative_to(REP_OUT).parts[0]
        log = REP / "logs" / f"{label}.log"
        if log.is_file() and "\nCHECK_DONE" in log.read_text(errors="replace"):
            runs[label] = path
    return runs


def stage1(records):
    """Per run: list of the stage-1 quantities outside the tolerance, and the largest deviations."""
    exact = ("parts", "retention", "retained", "Q")
    mode = {c: pd.Series([r[c] for r in records.values()]).mode()[0] for c in exact}
    median = {c: np.median(np.stack([r[c] for r in records.values()]), axis=0) for c in ("length", "distance")}
    scalar = ITER0["loss"] + ITER0["grad"]
    med = {c: float(np.median([r[c] for r in records.values()])) for c in scalar}
    out = {}
    for label, r in records.items():
        bad = [c for c in exact if r[c] != mode[c]]
        dev = {}
        for c in ("length", "distance"):
            dev[c] = float(np.abs(r[c] - median[c]).max()) if r[c].shape == median[c].shape else float("inf")
            if dev[c] > INIT_TOL:
                bad.append(c)
        for c in scalar:
            dev[c] = abs(r[c] - med[c]) / abs(med[c]) if med[c] else abs(r[c])
            if dev[c] > ITER0_REL:
                bad.append(c)
        out[label] = (bad, dev)
    return out


def main():
    pairs = pd.read_csv(DIST / "hostcheck_repeat_20261026.tsv", sep="\t")
    base = {c: float(pairs[SHORT[c]].max()) for c in COLUMNS}
    refs = [pd.read_csv(p) for p in REFS]
    mean_ref = {c: (refs[0][c].to_numpy() + refs[1][c].to_numpy()) / 2 for c in COLUMNS}

    runs = all_runs()
    records = {label: rec for label, path in runs.items() if (rec := stage1_record(path)) is not None}
    s1 = stage1(records)
    det_rows = []
    for label, rec in records.items():
        bad, dev = s1[label]
        sds0_ok = min(abs(rec["sds_loss0"] - r.sds_loss[0]) for r in refs) < SDS0_TOL
        det_rows.append({"run": label, "stage1": "一致" if not bad else "不一致", "outside": ",".join(bad),
                         "max_dev_length_px": f"{dev['length']:.2e}", "max_dev_distance_px": f"{dev['distance']:.2e}",
                         "max_rel_iter0": f"{max(v for k, v in dev.items() if k not in ('length', 'distance')):.2e}",
                         "pos0": f"{rec['pos_loss']:.7f}", "g_geo0": f"{rec['g_geo']:.7f}",
                         "sds0": f"{rec['sds_loss0']:.5f}", "sds0_ok": sds0_ok, "g_sds0": f"{rec['g_sds0']:.6f}"})
    pd.DataFrame(det_rows).to_csv(DIST / "hostcheck_determinism_20261026_v3.tsv", sep="\t", index=False)

    def verdict(diffs, factor):
        failed = [SHORT[c] for c in ("pos_loss", "geo_loss_total") if diffs[c] > factor * base[c]]
        if diffs["sds_loss"] > SDS_FAR * factor * base["sds_loss"]:
            failed.append("sds")
        return failed

    header = ["host", "gpu", "model", "uuid", "result", "failed", "result_no_margin", "failed_no_margin",
              "stage1", "sds0", "pos", "geo", "sds", "seconds", "attempt", "shared_with"]
    rows, passing, flips = [], [], []
    for host, idx, label, uuid, key in targets():
        attempt, text, done = latest_done(key)
        shared_file = SCHED / f"state/{key}.shared"
        row = dict(host=host, gpu=idx, model=label, uuid=uuid, attempt=attempt,
                   shared_with=shared_file.read_text().strip(",\n") if shared_file.exists() else "")
        run_label = f"{key}_a{attempt}"
        if key in NOT_JUDGED_V3 and not done:
            row["result"] = NOT_JUDGED_V3[key]
            rows.append(row)
            continue
        if not done or run_label not in records:
            row["result"] = "未実施" if attempt == 0 else ("実行中" if "CHECK_FAILED" not in text else "失敗")
            rows.append(row)
            continue
        m = re.search(r"^DONE  PosOnly_n16_s0 airplane/airplane_3 (\d+)s", text, re.M)
        row["seconds"] = int(m.group(1)) if m else ""
        run = pd.read_csv(OUT / run_label / RUN)
        bad, _ = s1[run_label]
        sds0_ok = min(abs(run.sds_loss[0] - r.sds_loss[0]) for r in refs) < SDS0_TOL
        pre = bad + ([] if sds0_ok else ["sds0"])
        diffs = {c: abs_rel(run[c].to_numpy(), mean_ref[c], mean_ref[c]) for c in COLUMNS}
        failed = pre + verdict(diffs, MARGIN)
        failed_nm = pre + verdict(diffs, 1.0)
        row.update(result="合格" if not failed else "不合格", failed=",".join(failed),
                   result_no_margin="合格" if not failed_nm else "不合格", failed_no_margin=",".join(failed_nm),
                   stage1="一致" if not bad else "不一致:" + ",".join(bad), sds0=f"{run.sds_loss[0]:.4f}",
                   **{SHORT[c]: f"{diffs[c]:.3f}" for c in COLUMNS})
        rows.append(row)
        if not failed:
            passing.append((host, uuid, label))
        if bool(failed) != bool(failed_nm):
            flips.append(f"{host}/{idx} {label}: 1.5 倍 {row['result']}、余裕なし {row['result_no_margin']}")
    for host, idx, label, uuid, reason in NOT_RUN:
        rows.append(dict(host=host, gpu=idx, model=label, uuid=uuid, result=reason))
    rows.sort(key=lambda r: (r["host"], r["gpu"]))

    n_bad = sum(r["stage1"] != "一致" for r in det_rows)
    lines = [
        f"1 段目（決定的な部分）: 終わった {len(records)} 回（1 画像確認と繰り返し）の中央値と比べる。",
        f"  初期配置: 各ストロークの部位・retention_4px・Q・残った部位と重みは完全一致、長さと部位までの距離は ±{INIT_TOL:g} px",
        f"  反復 0: pos・geo の損失、g_geo・g_pos、precision・recall、edge_w_sum・edge_nnz の相対差 ≤ {ITER0_REL:g}",
        f"  反復 0 の SDS（拡散モデルを通るので GPU の機種で変わる）は前回と同じく、基準の回との差 < {SDS0_TOL:g}",
        f"  結果: 不一致 {n_bad} 回 / {len(records)} 回",
        "2 段目（最終の損失）: 03/2・07/1 の繰り返しの全組の差の最大値 = "
        + ", ".join(f"{SHORT[c]} {base[c]:.4f}" for c in COLUMNS),
        f"  pos・geo は {MARGIN:g} 倍（" + ", ".join(f"{SHORT[c]} ≤ {MARGIN * base[c]:.3f}" for c in ("pos_loss", "geo_loss_total"))
        + f"）、sds はその {SDS_FAR:g} 倍を超えたときだけ不合格（sds ≤ {SDS_FAR * MARGIN * base['sds_loss']:.3f}）",
        "  余裕なし: pos ≤ {:.3f}, geo ≤ {:.3f}, sds ≤ {:.3f}".format(
            base["pos_loss"], base["geo_loss_total"], SDS_FAR * base["sds_loss"]),
        "1.5 倍と余裕なしで合否が入れ替わる GPU: " + ("; ".join(flips) if flips else "なし"),
    ]
    for r in rows:
        lines.append("  " + "  ".join(str(r.get(c, "")) for c in header))
    (DIST / "hostcheck_results_20261026_v3.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DIST / "hostcheck_detail_20261026_v3.tsv").write_text(
        "\t".join(header) + "\n" + "".join("\t".join(str(r.get(c, "")) for c in header) + "\n" for r in rows),
        encoding="utf-8")
    (DIST / "hostcheck_pass_20261026_v3.txt").write_text("".join(f"{h} {u} {m}\n" for h, u, m in passing), encoding="utf-8")
    (DIST / "gpu_pool_20261026_v3.txt").write_text("".join(f"{h} {u}\n" for h, u, _ in passing), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
