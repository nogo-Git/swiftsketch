"""tools/opt_timing_09.py on GPU 1 of npalgpu09 only (GPU-4a4787ae, the Ada left out of the teacher
expansion's pool, outputs/teacher_v2/expand_500/scheduler/pool_20261109.txt); the other Ada is the
expansion's and is not waited for.

Same steps, outputs (OUT = outputs/opt_timing_09, OUT/times.csv) and empty-GPU rules as
tools/opt_timing_09.py. In addition, at the start of each step, my other processes on the host
(user takei, not this worker nor its step) -> OUT/host_procs.csv: all of them, the python ones,
the running ones (state R), the python command lines (shortened), and the 1-minute load average.
The expansion on other GPUs of the host may take CPU; ControlSketch and V2 are measured under the
same conditions.

    sched     (detached, on npalgpu01) every 300 s, starts a worker on GPU 1 when it was free on
              two scans in a row; exits when the 42 steps are done (then report) or after 3
              workers in a row without a new step. OUT/STOP stops it.
    worker    (on npalgpu09, CUDA_VISIBLE_DEVICES = GPU 1) the steps not done
    report    as tools/opt_timing_09.py report

Usage: python tools/opt_timing_09_gpu1.py sched | worker | report
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import opt_timing_09 as base  # noqa: E402

GPU1 = "GPU-4a4787ae-3842-0668-44a2-8a4d1b1e038f"
base.ADAS = (GPU1,)
OUT = base.OUT
HOST = base.HOST
PROC_FIELDS = ["sample", "step", "start", "kept", "procs", "python", "running", "load1", "python_cmds"]
log = base.log
_step = base.step


def my_other_procs():
    me = os.getpid()
    rows = subprocess.run(["ps", "-u", "takei", "-o", "pid=,ppid=,stat=,args="], capture_output=True,
                          text=True).stdout.splitlines()
    procs = {}
    for line in rows:
        pid, ppid, stat, args = (line.split(None, 3) + [""])[:4]
        procs[int(pid)] = (int(ppid), stat, args)

    def mine(pid):  # this worker, its ancestors and descendants, and the ps itself
        if pid == me or procs[pid][2].startswith("ps -u takei"):
            return True
        p = me
        while p in procs:  # ancestors
            if p == pid:
                return True
            p = procs[p][0]
        p = pid
        while p in procs:  # descendants
            if procs[p][0] == me:
                return True
            p = procs[p][0]
        return False

    others = [procs[p] for p in procs if not mine(p)]
    py = [a for _, _, a in others if "python" in a.split()[0]]
    return {"procs": len(others), "python": len(py), "running": sum(s.startswith("R") for _, s, _ in others),
            "load1": os.getloadavg()[0], "python_cmds": " | ".join(sorted({a[:120] for a in py}))}


def step(gpu, model, cls, name):
    snap = my_other_procs()
    start = time.strftime("%Y-%m-%d %H:%M:%S")
    kept = _step(gpu, model, cls, name)
    path = OUT / "host_procs.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROC_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"sample": Path(base.name_of(cls)).stem, "step": name, "start": start, "kept": int(kept), **snap})
    return kept


base.step = step  # base.worker() calls step() through the module


def sched():
    log(f"START {HOST} {GPU1} only")
    streak, running, stalled, last = 0, False, 0, len(base.done())
    while len(base.done()) < len(base.chosen()) * len(base.STEPS):
        if (OUT / "STOP").exists():
            log("STOP file")
            return 0
        if running and "opt_timing_09_gpu1.py worker" not in (base.v2_timing_ssh(HOST, "pgrep -af 'opt_timing_09_gpu1[.]py worker'") or "x"):
            stalled = stalled + 1 if len(base.done()) == last else 0
            log(f"WORKER_GONE (done {len(base.done())})")
            running, last = False, len(base.done())
            if stalled >= 3:
                log("3 workers in a row without a new step; see worker.log, exits")
                return 1
        if not running:
            text = base.v2_timing_ssh(HOST, "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ===; "
                                            "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
            row = [r for r in (text or "").split("===")[0].splitlines() if r.startswith(GPU1)]
            free = bool(row) and int(row[0].split(",")[1]) < 1024 and GPU1 not in text.split("===")[1]
            streak = streak + 1 if free else 0
            if streak >= 2:
                base.v2_timing_ssh(HOST, f"cd {REPO}; CUDA_VISIBLE_DEVICES={GPU1} setsid nohup {base.PY} "
                                         f"tools/opt_timing_09_gpu1.py worker >> {OUT}/worker.log 2>&1 < /dev/null &", timeout=30)
                running, streak = True, 0
                log(f"WORKER_START {HOST} {GPU1}")
        time.sleep(300)
    log("ALL_DONE")
    return base.report()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "worker":  # V2 also calls ffmpeg for its video at the end, as ControlSketch does
        os.environ["PATH"] = f"{OUT / 'bin'}:{os.environ['PATH']}"
    if cmd in ("sched", "worker", "report") and len(sys.argv) == 2:
        return {"sched": sched, "worker": base.worker, "report": base.report}[cmd]()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
