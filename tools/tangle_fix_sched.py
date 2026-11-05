"""Scheduler of the tangle-fix comparison, task 6 (ControlSketch/run_tangle_fix.sh).

Every INTERVAL s (300):
  * on every GPU where a worker of mine runs, list the compute processes and their
    owners; a process of another user -> touch D/vacate/<uuid> (the worker finishes the
    run in progress and exits) and log FOREIGN.
  * a claim without `done` whose worker pid is gone -> moved to D/stale/ with the partial
    run directory (redone from the start).
  * GPUs: the latest pass list (ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt),
    A4000 first, then RTX6000Ada, A6000, A5000 (from 11-05 10:00, by request; before
    that only the A4000). A GPU free (no compute process, < 1 GiB) on two consecutive
    scans gets a worker (`worker UUID MODEL`) if a job is available for its model
    (images are fixed to one model, D/image_model/<sample>); at most MAX_GPUS.
  * SwiftSketch training first: when the last line of outputs/swiftsketch_runs/sched.log
    has waiting=<something other than ->, no worker is started on a non-A4000 GPU and the
    running non-A4000 workers are vacated (they finish their run). The A4000 are not
    used by the training.
  * every job complete (or skipped after 2 failures) -> ALL_DONE and exit.
D/STOP stops the scheduler and the workers (after their run).

Log: D/sched.log. Usage: setsid nohup python tools/tangle_fix_sched.py >> D/sched.events 2>&1 &
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = REPO / "outputs/tangle_fix"
PASS = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
INTERVAL = 300
MAX_GPUS = 10
ME = os.environ.get("USER", "takei")


def log(msg):
    with open(D / "sched.log", "a") as f:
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
        'pgrep -u $USER -f "run_tangle_fix.sh worker" -a')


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


CLS = {}


def jobs():
    out = []
    for line in open(D / "jobs.txt"):
        f = line.split()
        if len(f) == 3:
            CLS[f[2]] = f[1]
            out.append((f[0], f[2]))
    return out


def run_dir(c, s):
    return D / f"runs/{c}/{CLS[s]}/{s}/{s}_16_strokes_{c}_s0"


def complete(c, s):
    if c == "eqcheck":
        r = D / "eqcheck/RESULT"
        return r.exists() and r.stat().st_size > 0
    f = run_dir(c, s) / "final_svg.svg"
    return f.exists() and f.stat().st_size > 0


def failed_out(c, s):
    return len(list((D / "stale").glob(f"{c}__{s}.fail.*"))) >= 2


TRAIN_LOG = REPO / "outputs/swiftsketch_runs/sched.log"
ORDER = {"A4000": 0, "RTX6000Ada": 1, "A6000": 2, "A5000": 3}


def training_waits():
    try:
        last = TRAIN_LOG.read_text().splitlines()[-1]
    except (OSError, IndexError):
        return False
    for tok in last.split():
        if tok.startswith("waiting="):
            return tok.split("=", 1)[1] not in ("", "-")
    return False


def pinned(s):
    f = D / "image_model" / s
    return f.read_text().strip() if f.exists() else None


def main():
    pool = sorted((l.split() for l in open(PASS) if l.strip() and l.split()[2] in ORDER),
                  key=lambda r: (ORDER[r[2]], r[0], r[1]))
    model_of = {u: m for _, u, m in pool}
    hosts = sorted({h for h, _, _ in pool})
    streak = {u: 0 for _, u, _ in pool}
    log(f"START pool {len(pool)} GPUs: " + " ".join(f"{h}:{u[:12]}:{m}" for h, u, m in pool))
    while True:
        if (D / "STOP").exists():
            log("STOP file, exiting")
            return
        todo = [(c, s) for c, s in jobs() if not complete(c, s) and not failed_out(c, s)]
        if not todo:
            skipped = [(c, s) for c, s in jobs() if not complete(c, s)]
            log(f"ALL_DONE (skipped after 2 failures: {skipped})")
            return
        live, state = {}, {}
        for h in hosts:
            st = scan(h)
            if st is None:
                log(f"scan failed {h}")
                continue
            state[h] = st
            for u in st[2]:
                live[u] = h
        for u, h in live.items():
            others = [(pid, user) for pid, user in state[h][1].get(u, []) if user != ME]
            if others and not (D / "vacate" / u).exists():
                (D / "vacate" / u).touch()
                log(f"FOREIGN {h} {u} {others} -> vacate (finish current run, then exit)")
        for c in sorted((D / "claims").glob("*")):
            if (c / "done").exists() or not (c / "info").exists():
                continue
            info = dict(kv.split("=", 1) for kv in (c / "info").read_text().split() if "=" in kv)
            h, pid = info.get("host"), info.get("pid")
            rc, _ = ssh(h, f"kill -0 {pid} 2>/dev/null && ps -o args= -p {pid} | grep -q run_tangle_fix")
            if rc == 1:
                t = int(time.time())
                cond, sample = c.name.split("__", 1)
                shutil.move(str(c), str(D / "stale" / f"{c.name}.{t}"))
                part = run_dir(cond, sample) if cond != "eqcheck" else D / "eqcheck"
                if part.exists():
                    shutil.move(str(part), str(D / "stale" / f"run_{c.name}.{t}"))
                log(f"STALE claim {c.name} ({h} pid {pid} gone) -> stale/, will be redone")
        train_waits = training_waits()
        if train_waits:
            for u, h in live.items():
                if model_of.get(u, "A4000") != "A4000" and not (D / "vacate" / u).exists():
                    (D / "vacate" / u).touch()
                    log(f"TRAINING_WAITS {h} {u} -> vacate (finish current run, then exit)")
        unclaimed = [(c, s) for c, s in todo if not (D / "claims" / f"{c}__{s}").exists()]
        n_unclaimed = len(unclaimed)
        avail = {m: sum(1 for c, s in unclaimed if c != "eqcheck" and pinned(s) in (None, m)) for m in ORDER}
        started = 0
        started_m = {m: 0 for m in ORDER}
        for h, u, m in pool:
            if h not in state:
                streak[u] = 0
                continue
            gpus, procs, _ = state[h]
            free = u in gpus and gpus[u][1] < 1024 and not procs.get(u)
            streak[u] = streak[u] + 1 if free and u not in live else 0
            if (streak[u] >= 2 and avail[m] - started_m[m] > 0 and len(live) + started < MAX_GPUS
                    and not (train_waits and m != "A4000")):
                (D / "vacate" / u).unlink(missing_ok=True)
                rc, _ = ssh(h, f"cd {REPO}/ControlSketch && setsid nohup ./run_tangle_fix.sh worker {u} {m} "
                               f"> /dev/null 2>&1 < /dev/null & echo ok", timeout=15)
                log(f"WORKER start {h} {u} {m} rc={rc}")
                started += 1
                started_m[m] += 1
                streak[u] = 0
        n_done = sum(complete(c, s) for c, s in jobs())
        log(f"done={n_done}/{len(jobs())} running={len(todo) - n_unclaimed} workers={len(live)}"
            f" (+{started}) train_waits={int(train_waits)} free_streak="
            + ",".join(f"{h[-2:]}:{u[4:8]}={streak[u]}" for h, u, _ in pool))
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
