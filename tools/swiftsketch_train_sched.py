"""Scheduler of the SwiftSketch fine-tuning conditions (tools/swiftsketch_pipeline.py).

Every INTERVAL s (300) it scans the GPUs of the 48 GB pool (outputs/swiftsketch_data/
pool_48gb.txt, "host uuid" per line) over ssh: memory used and compute processes. A GPU
counts as free after two scans in a row with no compute process of anyone and < 1 GiB
used. For every condition not done whose prerequisite file exists and that has no live
worker, it starts a worker (setsid nohup, CUDA_VISIBLE_DEVICES = the GPU) on a free GPU,
RTX 6000 Ada first, at most MAX_WORKERS (4) at once. A worker records itself in
outputs/swiftsketch_runs/<cond>/worker.json; one whose process is gone is released, so
a condition that yielded (exit 3) or stopped starts again on the next free GPU and
continues where it was. Workers check the GPU themselves (every 50 training steps, and
before every other stage) and leave when someone else's process appears; nobody else's
process is ever touched.

Prerequisites: cond_ref none; cond_i / ii / iii outputs/swiftsketch_data/READY_selection_v2
(the 103 replacement images generated, checked and given features).

Events go to outputs/swiftsketch_runs/sched.events; outputs/swiftsketch_runs/STOP stops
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
POOL = REPO / "outputs/swiftsketch_data/pool_48gb.txt"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
CONDS = ["cond_ref", "cond_i", "cond_ii", "cond_iii"]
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
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024
            streak[u] = streak[u] + 1 if free else 0
        free = [u for _, u in pool if streak[u] >= 2 and u not in {w["gpu"] for w in running.values()}]
        free.sort(key=lambda u: 0 if "Ada" in gpus[u][1] else 1)
        waiting = [c for c in CONDS if c not in done and c not in running
                   and (c not in PREREQ or PREREQ[c].exists())]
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
            ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {PY} tools/swiftsketch_pipeline.py "
                      f"{cond} >> {log} 2>&1 < /dev/null &", timeout=30)
            running[cond] = worker
            streak[uuid] = 0
            event(f"WORKER_START {cond} {host} {uuid} {gpus[uuid][1]} (running {len(running)}/{MAX_WORKERS})")
        with (RUNS / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} running={','.join(sorted(running)) or '-'} "
                    f"done={','.join(done) or '-'} free={len(free)}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
