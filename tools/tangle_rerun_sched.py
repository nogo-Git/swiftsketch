"""Scheduler of the tangling-check rerun (ControlSketch/run_tangle_rerun.sh).

Every INTERVAL s (300):
  * on every GPU where a worker of mine runs, list the compute processes and their
    owners; a process of another user -> touch R/vacate/<uuid> (the worker finishes the
    image in progress and exits) and log FOREIGN.
  * a claim without `done` whose worker pid is gone -> moved to R/stale/ together with
    the partial run directory (the image is redone from the start).
  * GPUs: only the A4000 of the latest pass list
    (ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt). The SwiftSketch
    training uses the Ada / A6000 / A5000 of that list (and waits for them), so they are
    left to it. A GPU free (no compute process, < 1 GiB) on two consecutive scans gets
    a worker; at most MAX_GPUS (10) at once.
  * all 10 final_svg.svg present -> ALL_DONE, runs tools/tangle_rerun_analyze.py, exits.
R/STOP stops the scheduler and the workers (after their image).

Log: R/sched.log. Usage: setsid nohup python tools/tangle_rerun_sched.py >> R/sched.events 2>&1 &
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "outputs/tangle_check/rerun"
PASS = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
WORKER = REPO / "ControlSketch/run_tangle_rerun.sh"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
INTERVAL = 300
MAX_GPUS = 10
ME = os.environ.get("USER", "takei")


def log(msg):
    with open(R / "sched.log", "a") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")


def ssh(host, cmd, timeout=40):
    try:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ""


SCAN = ('nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits; echo ===; '
        'for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | tr -d " "); do '
        'u=${p%,*}; pid=${p#*,}; echo "$u $pid $(ps -o user= -p $pid)"; done; echo ===; '
        'pgrep -u $USER -f "run_tangle_rerun.sh worker" -a')


def scan(host):
    rc, out = ssh(host, SCAN)
    if rc != 0 and not out:
        return None
    parts = out.split("===\n")
    gpus, procs, workers = {}, {}, {}
    for line in parts[0].splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3:
            gpus[f[0]] = (f[1], int(f[2]) if f[2].isdigit() else 99999)
    if len(parts) > 1:
        for line in parts[1].splitlines():
            f = line.split()
            if len(f) >= 2:
                procs.setdefault(f[0], []).append((f[1], f[2] if len(f) > 2 else "?"))
    if len(parts) > 2:
        for line in parts[2].splitlines():
            f = line.split()
            if "worker" in f:
                workers[f[f.index("worker") + 1]] = f[0]
    return gpus, procs, workers


def samples():
    return [l.split()[0] for l in open(R / "selection.txt") if l.strip() and not l.startswith("#")]


def final(s):
    return R / f"runs/lion/{s}/{s}_16_strokes_R16_s0/final_svg.svg"


def main():
    pool = [l.split() for l in open(PASS) if l.strip() and l.split()[2] == "A4000"]
    hosts = sorted({h for h, _, _ in pool})
    streak = {u: 0 for _, u, _ in pool}
    log(f"START pool {len(pool)} A4000: " + " ".join(f"{h}:{u[:12]}" for h, u, _ in pool))
    while True:
        if (R / "STOP").exists():
            log("STOP file, exiting")
            return
        todo = [s for s in samples() if not (final(s).exists() and final(s).stat().st_size > 0)]
        if not todo:
            log("ALL_DONE")
            rc = subprocess.run([PY, str(REPO / "tools/tangle_rerun_analyze.py")],
                                capture_output=True, text=True)
            log(f"analyze rc={rc.returncode} {rc.stdout.strip().splitlines()[-1:] if rc.stdout else ''} "
                f"{rc.stderr.strip().splitlines()[-1:] if rc.stderr else ''}")
            return
        live = {}  # uuid -> host
        state = {}
        for h in hosts:
            st = scan(h)
            if st is None:
                log(f"scan failed {h}")
                continue
            state[h] = st
            for u in st[2]:
                live[u] = h
        # foreign processes on my GPUs
        for u, h in live.items():
            others = [(pid, user) for pid, user in state[h][1].get(u, []) if user != ME]
            if others and not (R / "vacate" / u).exists():
                (R / "vacate" / u).touch()
                log(f"FOREIGN {h} {u} {others} -> vacate (finish current image, then exit)")
        # stale claims
        for c in sorted((R / "claims").glob("*")):
            if (c / "done").exists() or not (c / "info").exists():
                continue
            info = dict(kv.split("=", 1) for kv in (c / "info").read_text().split() if "=" in kv)
            h, pid = info.get("host"), info.get("pid")
            rc, _ = ssh(h, f"kill -0 {pid} 2>/dev/null && ps -o args= -p {pid} | grep -q run_tangle_rerun")
            if rc == 1:
                t = int(time.time())
                shutil.move(str(c), str(R / "stale" / f"{c.name}.{t}"))
                part = R / f"runs/lion/{c.name}"
                if part.exists():
                    shutil.move(str(part), str(R / "stale" / f"run_{c.name}.{t}"))
                log(f"STALE claim {c.name} ({h} pid {pid} gone) -> stale/, will be redone")
        # start workers
        n_unclaimed = sum(1 for s in todo if not (R / "claims" / s).exists())
        started = 0
        for h, u, _ in pool:
            if h not in state:
                streak[u] = 0
                continue
            gpus, procs, _ = state[h]
            free = u in gpus and gpus[u][1] < 1024 and not procs.get(u)
            streak[u] = streak[u] + 1 if free and u not in live else 0
            if (streak[u] >= 2 and n_unclaimed - started > 0 and len(live) + started < MAX_GPUS):
                (R / "vacate" / u).unlink(missing_ok=True)
                rc, _ = ssh(h, f"cd {REPO}/ControlSketch && setsid nohup ./run_tangle_rerun.sh worker {u} "
                               f"> /dev/null 2>&1 < /dev/null & echo ok")
                log(f"WORKER start {h} {u} rc={rc}")
                started += 1
                streak[u] = 0
        done = len(samples()) - len(todo)
        log(f"done={done}/10 claimed_running={len(todo) - n_unclaimed} workers={len(live)}"
            f" (+{started}) free_streak=" + ",".join(f"{h[-2:]}:{u[4:8]}={streak[u]}" for h, u, _ in pool))
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
