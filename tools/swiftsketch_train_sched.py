"""Scheduler of the SwiftSketch fine-tuning conditions (tools/swiftsketch_pipeline.py).

Every INTERVAL s (300) it scans the GPUs of the pool (outputs/swiftsketch_data/
pool_train.txt, "host uuid" per line: the RTX 6000 Ada, A6000 and A5000 of the passed
GPUs) over ssh: memory used and compute processes. A GPU counts as free after two scans
in a row with no compute process of anyone and < 1 GiB used.

Stages: a worker takes its condition to the next milestone (5K, 10K, ...) and its
validation, then stops (pipeline ... COND UNTIL), up to MAX_PHASE (env, default 10000).
For the conditions whose prerequisite file exists, that are not at MAX_PHASE and have no
live worker, it starts workers on free GPUs (Ada first, then A6000, then A5000), at most
MAX_WORKERS (4) at once: the lagging conditions first (lowest next milestone), then by the
priority cond_iii, cond_ii, cond_i, cond_ref; a condition ahead does not wait for the others. When every condition
has the validation of MAX_PHASE (< 20000), it writes outputs/swiftsketch_runs/PHASE_CAP_REACHED
and exits (going on is decided then: run again with MAX_PHASE=20000). LAST_STEP=10000
MAX_PHASE=10000 (FIXED_STEP=10000): after the validation of 10K the workers go on to the
stages after it (choose, points, refine). A worker records itself in
outputs/swiftsketch_runs/<cond>/worker.json; one whose process is gone is released, so
a condition that yielded (exit 3) or stopped starts again on the next free GPU and
continues where it was. Workers check the GPU themselves (every 50 training steps, and
before every other stage) and leave when someone else's process appears; nobody else's
process is ever touched.

Prerequisites: cond_ref none; cond_i / ii / iii outputs/swiftsketch_data/READY_selection_v2
(the 103 replacement images generated, checked and given features).

Events go to outputs/swiftsketch_runs/sched.events, one line per scan to sched.log
(running, done, the next milestone per condition, waiting conditions, GPUs of the pool free in this scan); outputs/swiftsketch_runs/STOP stops
the scheduler (workers are not touched). The scheduler exits when every condition is done.

Usage: setsid nohup python tools/swiftsketch_train_sched.py >> outputs/swiftsketch_runs/sched.out 2>&1 < /dev/null &
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "outputs/swiftsketch_runs"
POOL = REPO / "outputs/swiftsketch_data/pool_train.txt"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
CONDS = ["cond_iii", "cond_ii", "cond_i", "cond_ref"]  # priority
LAST_STEP = int(os.environ.get("LAST_STEP", 20000))  # passed on to the workers, as FIXED_STEP
FIXED_STEP = int(os.environ.get("FIXED_STEP", 0))
MILESTONES = tuple(m for m in (5000, 10000, 20000) if m <= LAST_STEP)
MAX_PHASE = int(os.environ.get("MAX_PHASE", 10000))
RANK = (("Ada", 0), ("A6000", 1), ("A5000", 2))  # nothing else is used
PREREQ = {"cond_i": REPO / "outputs/swiftsketch_data/READY_selection_v2",
          "cond_ii": REPO / "outputs/swiftsketch_data/READY_selection_v2",
          "cond_iii": REPO / "outputs/swiftsketch_data/READY_selection_v2"}
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 4))
INTERVAL = int(os.environ.get("INTERVAL", 300))


def event(msg):
    with (RUNS / "sched.events").open("a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def ssh(host, cmd, timeout=90):
    try:
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                            "-o", "ConnectTimeout=10", host, cmd], capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def scan(hosts):
    """{uuid: (host, name, used_mib, apps)}"""
    out = {}
    for host in hosts:
        text = ssh(host, "nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits; echo ===; "
                         "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
        if text is None:
            event(f"SCAN_FAILED {host}")
            continue
        gpus, apps = text.split("===")
        for line in gpus.strip().splitlines():
            uuid, name, used = [x.strip() for x in line.split(",")]
            out[uuid] = (host, name, int(used), apps.count(uuid))
    return out


def alive(worker):
    if not worker["pid"]:  # just started; the worker writes its pid itself
        return time.time() - worker.get("t", 0) < 600
    text = ssh(worker["host"], f"ps -o cmd= -p {worker['pid']}; true")  # ps exits 1 for a pid that is gone
    if text is None:
        return None  # unknown
    return "swiftsketch_pipeline" in text


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    pool = [line.split() for line in POOL.read_text().splitlines() if line.strip()]
    hosts = sorted({h for h, _ in pool})
    streak = {u: 0 for _, u in pool}
    event(f"START pool {len(pool)} GPUs, max {MAX_WORKERS} workers")
    while True:
        if (RUNS / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        gpus = scan(hosts)
        running = {}
        for cond in CONDS:
            wfile = RUNS / cond / "worker.json"
            if wfile.exists():
                worker = json.loads(wfile.read_text())
                state = alive(worker)
                if state is False:
                    wfile.unlink()
                    event(f"WORKER_GONE {cond} {worker['host']} {worker['gpu']}")
                else:
                    running[cond] = worker
        done = [c for c in CONDS if (RUNS / c / "stages/all.done").exists()]
        if len(done) == len(CONDS):
            event("ALL_DONE")
            return 0
        # the milestone each condition goes to next (None: at MAX_PHASE); 20000 also stands for
        # the stages after it
        target = {c: next((m for m in MILESTONES if m <= MAX_PHASE
                           and not (RUNS / c / f"stages/val_{m}.done").exists()),
                          None if MAX_PHASE < MILESTONES[-1] else MILESTONES[-1]) for c in CONDS if c not in done}
        if all(t is None for t in target.values()) and not running:
            (RUNS / "PHASE_CAP_REACHED").write_text(f"{MAX_PHASE} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            event(f"PHASE_CAP_REACHED every condition validated at {MAX_PHASE}; scheduler exits")
            return 0
        rank = {u: next((r for k, r in RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        free = [u for _, u in pool if streak[u] >= 2 and u not in {w["gpu"] for w in running.values()}]
        free.sort(key=lambda u: rank[u])
        waiting = sorted((c for c in CONDS if c not in done and c not in running and target[c] is not None
                          and (c not in PREREQ or PREREQ[c].exists())), key=lambda c: (target[c], CONDS.index(c)))
        for cond in waiting:
            if len(running) >= MAX_WORKERS or not free:
                break
            uuid = free.pop(0)
            host = gpus[uuid][0]
            log = RUNS / cond / "worker.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            # a placeholder until the worker writes its own record (pid); a simple command in the
            # background, so that nothing keeps the ssh channel open
            worker = {"host": host, "gpu": uuid, "model": gpus[uuid][1], "pid": 0, "t": time.time(),
                      "start": time.strftime("%Y-%m-%d %H:%M:%S")}
            (RUNS / cond / "worker.json").write_text(json.dumps(worker))
            ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} LAST_STEP={LAST_STEP} FIXED_STEP={FIXED_STEP} setsid nohup {PY} tools/swiftsketch_pipeline.py "
                      f"{cond} {target[cond]} >> {log} 2>&1 < /dev/null &", timeout=30)
            running[cond] = worker
            streak[uuid] = 0
            waiting = [c for c in waiting if c != cond]
            event(f"WORKER_START {cond} until {target[cond]} {host} {uuid} {gpus[uuid][1]} (running {len(running)}/{MAX_WORKERS})")
        with (RUNS / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} running={','.join(sorted(running)) or '-'} "
                    f"done={','.join(done) or '-'} next={','.join(f'{c}:{t}' for c, t in target.items())} waiting={','.join(waiting) or '-'} "
                    f"free={len(free)} free_now={free_now}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
