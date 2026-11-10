"""ControlSketch and V2 seconds on the RTX 6000 Ada of npalgpu09 (GPU 1, GPU-4a4787ae).

The same 6 images and steps as tools/cs_timing.py (ControlSketch, n = 16 / 24 / 32) and
tools/v2_timing.py (V2: SAM3 in its own process, then T16 / T24 / T32 with that cache),
whose functions are used unchanged with OUT redirected:

    OUT/cs   ControlSketch: inputs (fresh copies of the original npz), runs, times.csv
    OUT/v2   V2: inputs (fresh copies), runs, sam3, logs, times.csv

The GPU must hold no compute process (of anyone, mine included) on two looks INTERVAL
(300) s apart before work starts; during a run it is looked at every 15 s and a process
not of the run stops it (its time and output are not kept) and the worker waits again.
Per image: ControlSketch n = 16 / 24 / 32, then V2 sam3 / T16 / T24 / T32.
ffmpeg (the video at the end of a run) comes from the environment's bin (npalgpu09 has
no system ffmpeg). OUT/STOP stops after the current step.

Usage (detached, on npalgpu09):
    CUDA_VISIBLE_DEVICES=GPU-4a4787ae-3842-0668-44a2-8a4d1b1e038f setsid nohup \
        python tools/timing_ada09.py worker >> OUT/worker.log 2>&1 < /dev/null &
    python tools/timing_ada09.py report      OUT/summary.md
"""

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_timing  # noqa: E402
import v2_timing  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/timing_ada09"
GPU = "GPU-4a4787ae-3842-0668-44a2-8a4d1b1e038f"
SELECTION = REPO / "outputs/v2_timing/selection.txt"  # = outputs/opt_compare/cs_timing/selection.txt

cs_timing.OUT = OUT / "cs"
v2_timing.OUT = OUT / "v2"
v2_timing.GPU = GPU
v2_timing.CS_TIMING = OUT / "cs"
# v2_timing.step runs its SAM3 step as "python <v2_timing __file__> sam3 ...": point it at
# this script, so that the child process also writes under OUT/v2 (see main: sam3).
v2_timing.__file__ = str(Path(__file__).resolve())
log = v2_timing.log


def prepare():
    root = Path(json.loads(cs_timing.SPLIT.read_text())["train_root"])
    rows = [line.split() for line in SELECTION.read_text().splitlines() if line.strip()]
    for sub in ("cs", "v2"):
        for cls, name in rows:
            target = OUT / sub / "inputs" / cls / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(root / cls / name, target)
        sel = OUT / sub / "selection.txt"
        if not sel.exists():
            sel.write_text(SELECTION.read_text())
    (OUT / "v2" / "logs").mkdir(parents=True, exist_ok=True)
    print(f"prepared {OUT}")


def cs_done(cls, name, n):
    return (cls, Path(name).stem, n) in cs_timing.done()


def worker():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu != GPU:
        raise SystemExit(f"{gpu} is not {GPU}")
    os.environ["PATH"] = str(Path(cs_timing.PY).parent) + ":" + os.environ["PATH"]
    model = os.popen(f"nvidia-smi --id={gpu} --query-gpu=name --format=csv,noheader").read().strip()
    if "Ada" not in model:
        raise SystemExit(f"{gpu} is {model}")
    log(f"WORKER pid {os.getpid()} {gpu} {model}")
    rows = [line.split() for line in SELECTION.read_text().splitlines() if line.strip()]
    while True:
        todo = []
        for cls, name in rows:
            todo += [("cs", cls, name, n) for n in v2_timing.NS if not cs_done(cls, name, n)]
            todo += [("v2", cls, name, s) for s in ("sam3", *(f"T{n}" for n in v2_timing.NS))
                     if (Path(name).stem, s) not in v2_timing.done()]
        if not todo:
            log("ALL DONE")
            return report()
        if not v2_timing.wait_empty(gpu):
            log("STOP file")
            return 0
        log(f"GPU empty on two looks; {len(todo)} steps left")
        for method, cls, name, step in todo:
            if (OUT / "STOP").exists() or not v2_timing.empty(gpu):
                break
            if method == "cs":
                ok = run_cs(gpu, model, cls, name, step)
            else:
                ok = v2_timing.step(gpu, model, cls, OUT / "v2" / "inputs" / cls / name, step)
            if not ok:
                break


def run_cs(gpu, model, cls, name, n):
    """One ControlSketch run, as the loop body of cs_timing.worker."""
    out = cs_timing.OUT
    stem = Path(name).stem
    shutil.rmtree(out / "runs" / cls / stem / f"{stem}_{n}_strokes", ignore_errors=True)
    start, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
    import subprocess
    with (out / f"log_{stem}_n{n}.txt").open("w") as f:
        proc = subprocess.Popen([cs_timing.PY, "run_controlsketch_var_data.py", "--input_root", str(out / "inputs"),
                                 "--output_dir", str(out / "runs"), "--categories", cls, "--strokes", str(n),
                                 "--rerun_existing"], cwd=cs_timing.CS_REPO, start_new_session=True,
                                stdout=f, stderr=f)
        while proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            foreign = [p for p in cs_timing.gpu_pids(gpu) if not cs_timing.descends(p, proc.pid)]
            if foreign and proc.poll() is None:
                os.killpg(proc.pid, 15)
                proc.wait()
                log(f"YIELD another process on {gpu} during CS {cls}/{name} n={n} (pids {foreign}); not kept")
                return False
    seconds = round(time.time() - t0, 1)
    if proc.returncode:
        raise SystemExit(f"failed ({proc.returncode}): CS {cls}/{name} n={n}")
    path = out / "times.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cs_timing.FIELDS)
        if new:
            w.writeheader()
        w.writerow({"class": cls, "sample": stem, "n": n, "seconds": seconds, "host": os.uname().nodename,
                    "gpu": gpu, "model": model, "start": start})
    log(f"CS {cls}/{name} n={n}: {seconds} s")
    return True


def report():
    v2_timing.report()  # writes OUT/v2/summary.md (its title names npalgpu01)
    text = (OUT / "v2" / "summary.md").read_text().splitlines()
    text[0] = "# V2 と ControlSketch の時間（npalgpu09 の RTX 6000 Ada、GPU 1、GPU にほかのプロセスなし）"
    (OUT / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
        return 0
    if cmd == "worker":
        return worker()
    if cmd == "report":
        return report()
    if cmd == "sam3" and len(sys.argv) == 4:
        return v2_timing.sam3(sys.argv[2], sys.argv[3])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
