"""Scheduler of (ii) / (iii) with 3,000 images (tools/swiftsketch_pipeline_3000.py), as
tools/swiftsketch_train_sched.py: every 300 s a scan over ssh, a GPU is free after two scans
in a row with no compute process of anyone and < 1 GiB used, a worker takes its condition to
5K and its validation, then to 10K and the stages after it; a worker that yields (someone
else on the GPU: it saves and exits 3) is started again on the next free GPU.

GPUs: the 48 GB GPUs of the passed list (outputs/swiftsketch_data/pool_48gb.txt) without
npalgpu03 (handed to another lab member). While the remake of the V2 teachers runs
(lists/v2_3000_final.txt not there yet), the GPUs of its pools
(outputs/teacher_v2/expand_500/scheduler/pool_20261114*.txt) are left alone and the workers
here are at most 10 minus the remake's active workers (its status.json); always at most
MAX_WORKERS (4).

cond_iii starts only when lists/v2_3000_final.txt is there and passes the check: 3,000 rows,
500 per class, every npz in v2_teacher with svg_16s / 24s / 32s of 16 / 24 / 32 paths.

When both are done it starts the evaluation (tools/swiftsketch_final_eval_3000.py sched,
detached, here) if that file exists, and exits. RUNS/STOP stops the scheduler (workers are not
touched). Events: RUNS/sched.events; a line per scan: RUNS/sched.log.

Usage: setsid nohup python tools/swiftsketch_train_sched_3000.py >> outputs/swiftsketch_runs_3000/sched.out 2>&1 < /dev/null &
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_train_sched as base  # noqa: E402

RUNS = REPO / "outputs/swiftsketch_runs_3000"
base.RUNS = RUNS  # base.event writes there
DATA = REPO / "outputs/swiftsketch_data"
POOL = DATA / "pool_48gb.txt"
EXCLUDED_HOSTS = ("npalgpu03",)
FINAL_V2 = DATA / "lists/v2_3000_final.txt"
REMAKE_POOLS = sorted((REPO / "outputs/teacher_v2/expand_500/scheduler").glob("pool_20261114*.txt"))
REMAKE_STATUS = REPO / "outputs/teacher_v2/expand_500_remake/scheduler/status.json"
TOTAL = 10  # with the remake
CONDS = ["cond_ii", "cond_iii"]
MILESTONES = (5000, 10000)
EVAL = REPO / "tools/swiftsketch_final_eval_3000.py"
event = base.event
_ssh = base.ssh


def ssh(host, cmd, timeout=150):  # the login on npalgpu08 takes 25-50 s
    return _ssh(host, cmd, max(timeout, 150))


base.ssh = ssh  # base.scan and base.alive call it through the module


def rows_of(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def final_v2_ok():
    if not FINAL_V2.exists():
        return False
    import numpy as np

    rows = rows_of(FINAL_V2)
    counts = {}
    for c, _ in rows:
        counts[c] = counts.get(c, 0) + 1
    problems = [] if len(rows) == 3000 and set(counts.values()) == {500} and len(counts) == 6 else [f"counts {counts}"]
    for c, f in rows:
        p = DATA / "v2_teacher" / c / f
        if not p.exists():
            problems.append(f"{c}/{f} missing")
            continue
        z = np.load(p, allow_pickle=True)
        problems += [f"{c}/{f} svg_{n}s" for n in (16, 24, 32)
                     if f"svg_{n}s" not in z.files or len(re.findall(r"<path", str(z[f"svg_{n}s"]))) != n]
    if problems:
        event(f"FINAL_V2_CHECK_FAILED {len(problems)}: {'; '.join(problems[:5])}")
    return not problems


def remake_running():
    return not FINAL_V2.exists()


def remake_active():
    try:
        return len(json.loads(REMAKE_STATUS.read_text())["active_workers"])
    except Exception:
        return 8


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    pool = [r for r in rows_of(POOL) if r[0] not in EXCLUDED_HOSTS]
    hosts = sorted({h for h, _ in pool})
    streak = {u: 0 for _, u in pool}
    v2_ok = False
    event(f"START pool {len(pool)} GPUs ({', '.join(f'{h} {u[:12]}' for h, u in pool)}), max {base.MAX_WORKERS} workers")
    while True:
        if (RUNS / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        remake = remake_running()
        blocked = {u for p in REMAKE_POOLS for _, u in rows_of(p)} if remake else set()
        cap = min(base.MAX_WORKERS, TOTAL - remake_active()) if remake else base.MAX_WORKERS
        gpus = base.scan(hosts)
        running = {}
        for cond in CONDS:
            wfile = RUNS / cond / "worker.json"
            if wfile.exists():
                worker = json.loads(wfile.read_text())
                state = base.alive(worker)
                if state is False:
                    wfile.unlink()
                    event(f"WORKER_GONE {cond} {worker['host']} {worker['gpu']}")
                else:
                    running[cond] = worker
        done = [c for c in CONDS if (RUNS / c / "stages/all.done").exists()]
        if len(done) == len(CONDS):
            event("ALL_DONE")
            if EVAL.exists():
                out = REPO / "outputs/swiftsketch_eval/final_3000"
                out.mkdir(parents=True, exist_ok=True)
                subprocess.run(f"cd {REPO}; setsid nohup {base.PY} {EVAL} sched >> {out}/sched.out 2>&1 < /dev/null &",
                               shell=True)
                event("EVAL_STARTED")
            return 0
        target = {c: next((m for m in MILESTONES if not (RUNS / c / f"stages/val_{m}.done").exists()), MILESTONES[-1])
                  for c in CONDS if c not in done}
        if not v2_ok and "cond_iii" not in done and "cond_iii" not in running:
            v2_ok = final_v2_ok()
        rank = {u: next((r for k, r in base.RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None and u not in blocked
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        free = [u for _, u in pool if streak[u] >= 2 and u not in {w["gpu"] for w in running.values()}]
        free.sort(key=lambda u: rank[u])
        waiting = [c for c in CONDS if c not in done and c not in running and (c != "cond_iii" or v2_ok)]
        for cond in list(waiting):
            if len(running) >= cap or not free:
                break
            uuid = free.pop(0)
            host = gpus[uuid][0]
            log = RUNS / cond / "worker.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            worker = {"host": host, "gpu": uuid, "model": gpus[uuid][1], "pid": 0, "t": time.time(),
                      "start": time.strftime("%Y-%m-%d %H:%M:%S")}
            (RUNS / cond / "worker.json").write_text(json.dumps(worker))
            ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_pipeline_3000.py "
                      f"{cond} {target[cond]} >> {log} 2>&1 < /dev/null &", timeout=30)
            running[cond] = worker
            streak[uuid] = 0
            waiting.remove(cond)
            event(f"WORKER_START {cond} until {target[cond]} {host} {uuid} {gpus[uuid][1]} (running {len(running)}/{cap})")
        with (RUNS / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} running={','.join(sorted(running)) or '-'} "
                    f"done={','.join(done) or '-'} next={','.join(f'{c}:{t}' for c, t in target.items())} "
                    f"waiting={','.join(waiting) or '-'} v2_final={'ok' if v2_ok else 'no'} remake={'on' if remake else 'off'} "
                    f"cap={cap} free={len(free)} free_now={free_now}\n")
        time.sleep(base.INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
