"""Write output_v2_logs/OVERNIGHT_REPORT.txt from the logs; reads only, starts nothing.

Called by coordinator.sh every 5 minutes, and safe to run by hand.
"""

import datetime as dt
import glob
import re
from collections import Counter, defaultdict
from pathlib import Path

CS = Path("/home/takei/sketch/swiftsketch/ControlSketch")
LOGS = CS / "output_v2_logs"
DIST = LOGS / "dist"
ANALYSIS = Path("/home/takei/sketch/swiftsketch/outputs/analysis")
OUT = LOGS / "OVERNIGHT_REPORT.txt"

PHASES = {
    8: [("output_v2_ablate", f"{m}_n16_s0") for m in ("NoSDS", "PosOnly", "CovOnly")],
    9: [("output_v2_ablate", f"NoSDS_n{n}_s0") for n in (24, 32)],
    10: [("output_v2_kmgeo", f"KMgeo_n{n}_s{s}") for s in (1, 2) for n in (16, 24, 32)]
        + [("output_v2_d0b", f"D0b_b035_n32_s{s}") for s in (1, 2)],
    11: [("output_v2_ablate", f"{m}_n{n}_s0") for m in ("PosOnly", "CovOnly") for n in (24, 32)],
}
PHASE_NAMES = {8: "n=16 の A・B・C（npalgpu01 のチェーン）",
               9: "n=24/32 の A（npalgpu01 のチェーン）",
               10: "ControlSketch＋幾何損失 seed 1・2、D0b n=32 β=0.35 seed 1・2（分担）",
               11: "n=24/32 の B・C（分担）"}


def done_count(root, tag):
    return len(glob.glob(str(CS / root / tag / "*/*/*/final_svg.svg")))


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def workers():
    """[(host, uuid, model, start, log)] of every run_v2_dist.sh worker that started."""
    out = []
    for log in sorted(p for p in LOGS.glob("dist_*_gpu*.log") if not re.search(r"\.v\d\.log$", p.name)):
        m = re.search(r"^WORKER host=(\S+) gpu=(\S+) model=(.+?) pid=\d+ start=(.+)$", read(log), re.M)
        if m:
            out.append((*m.groups(), log))
    return out


def claims():
    """{key: dict(info, done)} from dist/claims."""
    out = {}
    for d in (DIST / "claims").glob("*"):
        info = dict(line.split("=", 1) for line in read(d / "info").splitlines() if "=" in line)
        done = dict(line.split("=", 1) for line in read(d / "done").splitlines() if "=" in line)
        out[d.name] = {"info": info, "done": done}
    return out


def eta(lines, now):
    """Finish estimate from the pool's completions over the last 2 hours."""
    cl = claims()
    ends = []
    for c in cl.values():
        if c["done"].get("end"):
            ends.append(dt.datetime.strptime(c["done"]["end"], "%Y-%m-%d %H:%M:%S"))
    recent = [e for e in ends if (now - e).total_seconds() <= 7200]
    remaining = sum(50 * len(PHASES[p]) - sum(done_count(r, t) for r, t in PHASES[p]) for p in (10, 11))
    if remaining == 0:
        lines.append("  フェーズ 10・11 の run はすべて終わっています。")
        return
    if len(recent) < 3:
        lines.append(f"  フェーズ 10・11 の残り {remaining} 本（完了ペースがまだ測れないため見込みは未算出）")
        return
    span = max((now - min(recent)).total_seconds(), 600)
    rate = len(recent) / span * 3600
    finish = now + dt.timedelta(hours=remaining / rate)
    lines.append(f"  フェーズ 10・11 の残り {remaining} 本、直近 2 時間の分担ペース {rate:.1f} 本/時 → "
                 f"run の終了見込み {finish:%m-%d %H:%M}（評価はその後 30〜60 分）")


def chain_status(lines):
    text = read(LOGS / "chain_ablate.log")
    phase_lines = [l for l in text.splitlines() if l.startswith("===") or "done" in l or "STOP" in l]
    lines.append("  npalgpu01 チェーン（PHASES=\"8 9 10 11\"、10-05 22:52 起動）: "
                 + (phase_lines[-1] if phase_lines else "記録なし"))
    for p in (8, 9, 10, 11):
        counter, queue = LOGS / f"phase{p}_counter", LOGS / f"phase{p}_queue.txt"
        if queue.is_file():
            q = len(read(queue).splitlines())
            lines.append(f"    phase {p}: キューの {min(int(read(counter).strip() or 0), q)}/{q} 本に着手")


def main():
    now = dt.datetime.now()
    lines = [f"OVERNIGHT_REPORT  （自動更新: {now:%Y-%m-%d %H:%M}、coordinator.sh が 5 分ごとに書き直します）", ""]

    lines.append("■ 1. 使ったマシンと GPU、起動した時刻")
    lines.append("  npalgpu01: RTX A6000 ×1・RTX A4000 ×2（GPU 2 は故障）。既存のチェーンがフェーズ 8・9（と残りがあれば 10・11）を実行")
    by_host = defaultdict(list)
    for host, uuid, model, start, _ in workers():
        by_host[host].append(f"{model.replace('NVIDIA ', '')} [{uuid[:12]}] 起動 {start}")
    for host in sorted(by_host):
        lines.append(f"  {host}: " + "; ".join(by_host[host]))
    lines.append("")

    lines.append("■ 2. マシンごとの 1 画像確認（PosOnly n=16 airplane_3、loss_history.csv を npalgpu01 と比較）")
    lines.extend("  " + l for l in (read(DIST / "hostcheck_results.txt").splitlines() or ["（未記入）"]))
    lines.append("")

    lines.append("■ 3. 進み具合")
    total_done = total_all = 0
    for p, cells in PHASES.items():
        done = sum(done_count(r, t) for r, t in cells)
        total = 50 * len(cells)
        total_done += done
        total_all += total
        lines.append(f"  フェーズ {p:2d}  {done:3d}/{total} 本  {PHASE_NAMES[p]}")
        lines.append("      " + "  ".join(f"{t}:{done_count(r, t)}" for r, t in cells))
    lines.append(f"  合計 {total_done}/{total_all} 本")
    cl = claims()
    running = [k for k, c in cl.items() if not c["done"]]
    per_host = Counter(c["info"].get("host", "?") for c in cl.values() if c["done"])
    lines.append(f"  分担 worker: 完了 {sum(per_host.values())} 本（" +
                 ", ".join(f"{h} {n}" for h, n in sorted(per_host.items())) + f"）、実行中 {len(running)} 本")
    chain_status(lines)
    eta(lines, now)
    lines.append("")

    lines.append("■ 4. 使えなかったマシン・起動しなかった run と理由")
    lines.extend("  " + l for l in (read(DIST / "notes.txt").splitlines() or ["（なし）"]))
    failed = sorted({p.name.split(".")[0] for p in (DIST / "attempts").glob("*")})
    if failed:
        lines.append(f"  失敗して再実行に回した run: {len(failed)} 件（dist/attempts/）: " + ", ".join(failed[:20]))
    stopped = [w for w in workers() if "TWO_FAILURES_IN_A_ROW" in read(w[4]) or "CODE_CHANGED" in read(w[4])]
    for host, uuid, model, _, log in stopped:
        lines.append(f"  worker 停止: {host} {model} ({log.name})")
    lines.append("")

    lines.append("■ 5. 評価とフェーズ 8 の結果")
    for line in read(DIST / "coordinator.log").splitlines()[-15:]:
        lines.append("  " + line)
    summary = read(ANALYSIS / "geo_ablation/summary.txt")
    n16 = summary.split("## n = 24")[0] if summary else ""
    if "\nA " in n16 and "not evaluated" not in n16.split("\nA ", 1)[1].splitlines()[0]:
        lines.append("  n=16 の表（outputs/analysis/geo_ablation/summary.txt より）:")
        lines.extend("    " + l for l in n16.strip().splitlines())
        gpu_part = summary.split("## paired Δ vs D0b by the GPU")[1:] if summary else []
        if gpu_part:
            lines.append("  GPU 別の対応差（同じ表の末尾）:")
            lines.extend("    " + l for l in ("## paired Δ vs D0b by the GPU" + gpu_part[0]).strip().splitlines())
        fig = ANALYSIS / "figure_geo_ablation/geo_ablation_n16.png"
        lines.append(f"  定性比較の図: {fig if fig.is_file() else '（未作成）'}")
        lines.append("  画像の選び方: アルファベット順で最初の 5 クラス（airplane, bicycle, elephant, fish, flower）の、"
                     "評価用 50 枚の中で番号が最も小さい画像（tools/make_geo_ablation_figure.py）")
    else:
        lines.append("  フェーズ 8 の評価はまだです（npalgpu01 のチェーンが run の後に評価し、その後 DreamSIM・表・図を自動で作ります）。")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
