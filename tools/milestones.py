"""Milestones of the running jobs, one line each, appended to outputs/milestones.log (detached).

Every INTERVAL s (300) it looks at small files only (marks, stage files, summary.json,
times.csv) and at the bytes appended to the logs since the last look (never a whole log),
and writes each milestone once (what was written: outputs/milestones.state.json):

    the replacement teacher images done, with the check (checks_add/verify.json), and
    READY_selection_v2
    per condition: the validation of 5K / 10K / 20K (F4 per n and their mean), the chosen
    step, the refinement network, everything
    the comparison with the optimization: the 360 runs, everything (with failed attempts)
    ControlSketch timing on the Ada: 18 runs (mean seconds per n)
    every condition validated at the phase cap (PHASE_CAP_REACHED of the training scheduler)
    abnormal: a scheduler (or after_replacement.py) gone before its end; in the appended
    lines of a worker log FAILED, TWO_FAILURES_IN_A_ROW, CODE_CHANGED, Traceback, "failed (",
    out of memory
    waiting: training left (conditions waiting in the last line of sched.log) but no
    training worker running for IDLE_HOURS (2) in a row, with the most pool GPUs free in
    one scan meanwhile; a training worker the scheduler holds (worker.json) whose process
    is gone on two looks in a row (or a placeholder older than 15 min)

Usage: setsid nohup python tools/milestones.py >> outputs/milestones.out 2>&1 < /dev/null &
"""

import csv
import re
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
O = REPO / "outputs"
LOG = O / "milestones.log"
STATE = O / "milestones.state.json"
INTERVAL = int(os.environ.get("INTERVAL", 300))
CONDS = ("cond_ref", "cond_i", "cond_ii", "cond_iii")
RUNS = O / "swiftsketch_runs"
DIST_ADD = O / "teacher_v2/dist_add"
OPT = O / "opt_compare/dist"
CST = O / "opt_compare/cs_timing"
READY = O / "swiftsketch_data/READY_selection_v2"
KEYWORDS = ("FAILED", "TWO_FAILURES_IN_A_ROW", "CODE_CHANGED", "Traceback", "failed (", "out of memory")
CHUNK = 1 << 20
IDLE_HOURS = 2


def all_conds_done():
    return all((RUNS / c / "stages/all.done").exists() for c in CONDS)


def cs_rows():
    path = CST / "times.csv"
    return list(csv.DictReader(path.open())) if path.exists() else []


# (name, pgrep pattern, finished)
SCHEDULERS = (
    ("差し替えのスケジューラ", "run_teacher_v2_add_sched[.]sh", lambda: (DIST_ADD / "marks/ALL_DONE").exists()),
    ("差し替え後の確認・特徴", "after_replacement[.]py", lambda: READY.exists()
     or (O / "teacher_v2/checks_add/verify.json").exists() and not json.loads(
         (O / "teacher_v2/checks_add/verify.json").read_text())["ok"]),
    ("学習のスケジューラ", "swiftsketch_train_sched[.]py", lambda: all_conds_done() or (RUNS / "PHASE_CAP_REACHED").exists()),
    ("最適化との比較のスケジューラ", "run_opt_compare_sched[.]sh", lambda: (OPT / "marks/ALL_DONE").exists()),
    ("ControlSketch の時間のスケジューラ", "cs_timing[.]py sched", lambda: len(cs_rows()) >= 18),
)


def worker_logs():
    yield from DIST_ADD.glob("worker_*.log")
    yield from OPT.glob("worker_*.log")
    for c in CONDS:
        yield RUNS / c / "worker.log"
    yield CST / "worker.log"
    yield O / "teacher_v2/checks_add/features.log"
    yield O / "teacher_v2/checks_add/after.log"


def write(state, key, text):
    if key in state["logged"]:
        return
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {text}\n")
    state["logged"].append(key)


def appended(state, path):
    """the lines appended to path since the last look (at most CHUNK bytes)"""
    if not path.exists():
        return []
    size = path.stat().st_size
    start = state["offsets"].get(str(path))
    if start is None or start > size:
        state["offsets"][str(path)] = size  # first look: from now on
        return []
    if size - start > CHUNK:
        start = size - CHUNK
    with path.open("rb") as f:
        f.seek(start)
        data = f.read(size - start)
    state["offsets"][str(path)] = size
    return data.decode(errors="replace").splitlines()


def f4(cond, step):
    summary = json.loads((RUNS / cond / f"val/{step}/scores/summary.json").read_text())
    per = {n: summary[f"n{n}_s0"]["F4"] for n in (16, 24, 32)}
    return f"F4 平均 {st.mean(per.values()):.3f}（" + "・".join(f"n{n} {v:.3f}" for n, v in per.items()) + "）"


def last_line(path):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 4096))
        lines = f.read().decode(errors="replace").splitlines()
    return lines[-1] if lines else ""


def idle(state):
    fields = dict(x.split("=", 1) for x in last_line(RUNS / "sched.log").split() if "=" in x)
    s = state.setdefault("idle", {"since": None, "max_free": 0, "logged": False})
    if fields.get("running", "-") != "-" or fields.get("waiting", "-") == "-":
        s.update(since=None, max_free=0, logged=False)
        return
    s["since"] = s["since"] or time.time()
    s["max_free"] = max(s["max_free"], int(fields.get("free_now", 0)))
    if time.time() - s["since"] >= IDLE_HOURS * 3600 and not s["logged"]:
        s["logged"] = True
        start = time.strftime("%m-%d %H:%M", time.localtime(s["since"]))
        write(state, f"idle_{int(s['since'])}", f"待ち：{start} から {IDLE_HOURS} 時間、学習のワーカーが 1 本もない"
              f"（待っている条件 {fields.get('waiting')}、その間に 1 回のスキャンで空いていた GPU は最大 {s['max_free']} 台）")


def phantom(state):
    counts = state.setdefault("phantom", {})
    for c in CONDS:
        wfile = RUNS / c / "worker.json"
        if not wfile.exists():
            counts.pop(c, None)
            continue
        try:
            w = json.loads(wfile.read_text())
        except ValueError:
            continue
        if not w.get("pid"):
            if time.time() - w.get("t", time.time()) > 900:
                write(state, f"phantom_{c}_{int(w.get('t', 0))}", f"異常：{c} の起動待ちの記録が 15 分以上残っている（{w['host']} {w['gpu']}）")
            continue
        try:
            out = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", w["host"],
                                  f"ps -o pid= -p {w['pid']}; true"], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            continue
        if out.returncode != 0:
            continue  # unknown
        key = f"{c}_{w['host']}_{w['pid']}"
        counts[c] = [key, counts[c][1] + 1] if c in counts and counts[c][0] == key else [key, 1]
        if out.stdout.strip():
            counts[c] = [key, 0]
        elif counts[c][1] >= 2:
            write(state, f"phantom_{key}", f"異常：スケジューラが動いていると見なす {c} のワーカー（{w['host']} pid {w['pid']}）が存在しない")


def look(state):
    verify = O / "teacher_v2/checks_add/verify.json"
    if verify.exists():
        v = json.loads(verify.read_text())
        text = (f"差し替えの生成 完了、確認 OK（{v['images']} 枚、svg_16s/24s/32s が final_svg.svg と一致、ほかのキーは元のまま）"
                if v["ok"] else f"差し替えの生成 完了、確認 NG：{len(v['problems'])} 件、例 {v['problems'][:2]}")
        write(state, "replace_verify", text)
    if READY.exists():
        write(state, "ready", "V2 側の画像特徴の追加 完了、READY_selection_v2 → (i)〜(iii) の学習が開始可能に")
    for c in CONDS:
        stages = RUNS / c / "stages"
        for step in (5000, 10000, 20000):
            if (stages / f"val_{step}.done").exists():
                try:
                    text = f4(c, step)
                    if step > 5000:  # the gain from the previous milestone (each condition against itself)
                        prev = {5000: None, 10000: 5000, 20000: 10000}[step]
                        now, before = (json.loads((RUNS / c / f"val/{m}/scores/summary.json").read_text())
                                       for m in (step, prev))
                        text += f"、{prev // 1000}K からの伸び " + "・".join(
                            f"n{n} {now[f'n{n}_s0']['F4'] - before[f'n{n}_s0']['F4']:+.3f}" for n in (16, 24, 32))
                except (OSError, KeyError, ValueError) as e:
                    text = f"（F4 を読めず：{e}）"
                write(state, f"{c}_val_{step}", f"{c} {step // 1000}K の検証 完了：{text}")
        if (stages / "choose.done").exists():
            step = json.loads((RUNS / c / "chosen.json").read_text())["chosen_step"]
            write(state, f"{c}_choose", f"{c} 選んだステップ {step // 1000}K")
        if (stages / "refine.done").exists():
            write(state, f"{c}_refine", f"{c} 精製ネットワーク 完了")
        if (stages / "all.done").exists():
            write(state, f"{c}_all", f"{c} すべて完了（final.json）")
    for mark, text in (("RUNS_DONE", "最適化との比較 V2 の 360 回 完了"), ("ALL_DONE", "最適化との比較 完了（SAM 3 の 600 枚も）")):
        if (OPT / "marks" / mark).exists():
            failed = len(list((OPT / "attempts").glob("*"))) if (OPT / "attempts").exists() else 0
            write(state, f"opt_{mark}", f"{text}、失敗した試行 {failed}")
    if (RUNS / "PHASE_CAP_REACHED").exists():
        cap = (RUNS / "PHASE_CAP_REACHED").read_text().split()[0]
        write(state, f"cap_{cap}", f"全条件の {int(cap) // 1000}K の検証 完了（学習のスケジューラは終了、続けるかの判断待ち）")
    idle(state)
    phantom(state)
    rows = cs_rows()
    if len(rows) >= 18:
        per = {n: st.mean(float(r["seconds"]) for r in rows if r["n"] == str(n)) for n in (16, 24, 32)}
        write(state, "cs_timing", "ControlSketch の時間（Ada）測定 完了：" + "・".join(f"n{n} {s:.0f} 秒" for n, s in per.items()))

    procs = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    for name, pattern, finished in SCHEDULERS:
        running = re.search(pattern, procs) is not None
        if running:
            state["seen"][name] = True
        elif state["seen"].get(name) and not finished():
            write(state, f"gone_{name}_{int(time.time() // 3600)}", f"異常：{name} が終了の前に止まった")
            state["seen"][name] = False
    for path in worker_logs():
        for line in appended(state, path):
            if any(k in line for k in KEYWORDS):
                write(state, f"err_{path}_{state['offsets'][str(path)]}",
                      f"異常：{path.relative_to(REPO)}：{line.strip()[:200]}")
                break


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {"logged": [], "offsets": {}, "seen": {}}
    write(state, f"start_{int(time.time())}", "記録を開始")
    while True:
        look(state)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(STATE)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
