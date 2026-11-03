"""Seconds of ControlSketch on an RTX 6000 Ada, with the settings of the original teacher data.

    select   per class 1 of the 120 images of the comparison with the optimization
             (outputs/opt_compare/selection.txt), random.Random(f"{SEED}-cstime-{class}").choice;
             a copy of the original npz in OUT/inputs/<class>/ (object_sketching.py writes the
             svg into its target, so never the original nor the comparison's copies)
    worker   (on the GPU $CUDA_VISIBLE_DEVICES) for every (image, n = 16 / 24 / 32) not done:
             ~/sketch/swiftsketch-controlsketch/run_controlsketch_var_data.py --input_root
             OUT/inputs --output_dir OUT/runs --categories <class> --strokes <n>
             --rerun_existing (its defaults otherwise: 2,000 iterations, depth, conditioning
             0.15, guidance 100, seed 0, no object name, as the original outputs' config.npy),
             one process per run; wall seconds -> OUT/times.csv. Another user's process on
             the GPU before or after a run: the time is not kept, exit 3
    sched    (detached) waits for outputs/opt_compare/dist/marks/ALL_DONE, then every 300 s
             scans the Ada GPUs of outputs/swiftsketch_data/pool_48gb.txt and starts one worker
             on one free on two scans in a row (no process, < 1 GiB used); exits when the 18
             runs are done (or after two workers in a row without a new run)

Usage: python tools/cs_timing.py select | worker | sched
"""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402

OUT = REPO / "outputs/opt_compare/cs_timing"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
SPLIT = REPO / "outputs/data_split_20261027/split.json"
CS_REPO = Path.home() / "sketch/swiftsketch-controlsketch"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
AFTER = REPO / "outputs/opt_compare/dist/marks/ALL_DONE"
POOL = REPO / "outputs/swiftsketch_data/pool_48gb.txt"
SEED = 20261103
NS = (16, 24, 32)
FIELDS = ["class", "sample", "n", "seconds", "host", "gpu", "model", "start"]


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def chosen():
    return [line.split() for line in (OUT / "selection.txt").read_text().splitlines() if line.strip()]


def done():
    path = OUT / "times.csv"
    return {(r["class"], r["sample"], int(r["n"])) for r in csv.DictReader(path.open())} if path.exists() else set()


def select():
    rows = [line.split() for line in SELECTION.read_text().splitlines() if line.strip()]
    root = Path(json.loads(SPLIT.read_text())["train_root"])
    picked = []
    for cls in dict.fromkeys(c for c, _ in rows):
        name = random.Random(f"{SEED}-cstime-{cls}").choice(sorted(n for c, n in rows if c == cls))
        (OUT / "inputs" / cls).mkdir(parents=True, exist_ok=True)
        if not (OUT / "inputs" / cls / name).exists():
            shutil.copy2(root / cls / name, OUT / "inputs" / cls / name)
        picked.append(f"{cls} {name}\n")
    (OUT / "selection.txt").write_text("".join(picked))
    print("".join(picked), end="")
    return 0


def worker():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    model = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout
    model = next(line.split(",", 1)[1].strip() for line in model.splitlines() if line.startswith(gpu))
    if "Ada" not in model:
        raise SystemExit(f"{gpu} is {model}, not an Ada")
    for cls, name in chosen():
        for n in NS:
            if (cls, Path(name).stem, n) in done():
                continue
            if other_users_on(gpu):
                log(f"YIELD other users on {gpu} before {cls}/{name} n={n}")
                return 3
            shutil.rmtree(OUT / "runs" / cls / Path(name).stem / f"{Path(name).stem}_{n}_strokes", ignore_errors=True)
            start, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
            rc = subprocess.run([PY, "run_controlsketch_var_data.py", "--input_root", str(OUT / "inputs"),
                                 "--output_dir", str(OUT / "runs"), "--categories", cls, "--strokes", str(n),
                                 "--rerun_existing"], cwd=CS_REPO).returncode
            seconds = round(time.time() - t0, 1)
            if rc:
                raise SystemExit(f"failed ({rc}): {cls}/{name} n={n}")
            others = other_users_on(gpu)
            if others:
                log(f"YIELD other users on {gpu} after {cls}/{name} n={n}: {','.join(others)}; time not kept")
                return 3
            path = OUT / "times.csv"
            new = not path.exists()
            with path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow({"class": cls, "sample": Path(name).stem, "n": n, "seconds": seconds,
                            "host": os.uname().nodename, "gpu": gpu, "model": model, "start": start})
            log(f"{cls}/{name} n={n}: {seconds} s")
    log("ALL DONE")
    return 0


def ssh(host, cmd, timeout=60):
    try:
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
                            "ConnectTimeout=10", host, cmd], capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def sched():
    pool = [line.split() for line in POOL.read_text().splitlines() if line.strip()]
    streak, current, stalled, last = {}, None, 0, len(done())
    log("START")
    while len(done()) < len(chosen()) * len(NS):
        if (OUT / "STOP").exists():
            log("STOP file")
            return 0
        if AFTER.exists():
            if current and "cs_timing.py worker" not in (ssh(current[0], "pgrep -af 'cs_timing[.]py worker'") or "x"):
                log(f"WORKER_GONE {current[0]} {current[1]} (done {len(done())})")
                stalled, last, current = (stalled + 1 if len(done()) == last else 0), len(done()), None
                if stalled >= 2:
                    log("two workers in a row without a new run; see worker.log, exits")
                    return 1
            if current is None:
                for host, uuid in pool:
                    text = ssh(host, "nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits; "
                                     "echo ===; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
                    row = [r for r in (text or "").split("===")[0].splitlines() if r.startswith(uuid)]
                    if not row or "Ada" not in row[0]:
                        continue
                    free = int(row[0].split(",")[2]) < 1024 and uuid not in text.split("===")[1]
                    streak[uuid] = streak.get(uuid, 0) + 1 if free else 0
                    if streak[uuid] >= 2:
                        ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {PY} tools/cs_timing.py worker "
                                  f">> {OUT}/worker.log 2>&1 < /dev/null &", timeout=30)
                        current, streak[uuid] = (host, uuid), 0
                        log(f"WORKER_START {host} {uuid}")
                        break
        time.sleep(300)
    log("ALL_DONE")
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    if cmd in ("select", "worker", "sched"):
        return {"select": select, "worker": worker, "sched": sched}[cmd]()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
