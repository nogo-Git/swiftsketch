"""SwiftSketch models on the 800 Unseen images of the Seen / Unseen large evaluation (GPU; jobs + a scheduler).

The user's request of 12/3: without waiting for SAM 3, generate the Unseen 800 with the public weights,
(ii) 500, (iii) 500, F1, A and C2, n = 16 / 24 / 32 x seeds 0 / 1 / 2, and score them (F4 / P4 / R4,
Recognition, Top-1 / Top-3, DreamSim, MS-SSIM; R_out and R_elem are added on the CPU by
tools/seen_unseen_collect.py, R_elem once the SAM 3 of a class is done). A GPU is borrowed for a
short time: one worker at a time, at most MAX_JOBS jobs per worker.

Everything as the final evaluation (tools/swiftsketch_final_eval.py, whose functions are imported and
used unchanged: check_gpu / run / redraw / gpu_name): ncond.generate_n with guidance 2.5, batch 24,
the 224 canvas, every sketch drawn again with the main table's line (stroke-width 5.0 at 512, tag
n<n>_s<seed>_w5) and both scored with tools/swiftsketch_eval.py score.

Images   outputs/seen_unseen_large/unseen_data/<class>/<class>_<seed>.npz (800, SDXL seeds 200000+)
Data     prep: features (tools/swiftsketch_features_add.py) -> OUT/data_unseen800, references and their
         TEED edges (tools/swiftsketch_eval.py refs) -> OUT/refs/unseen800
Models   public   SwiftSketch/save (the first n of 32 strokes; as swiftsketch_final_eval.PUBLIC)
         ii500    outputs/swiftsketch_runs_3000/cond_ii/final.json
         iii500   outputs/swiftsketch_runs_3000/cond_iii/final.json
         F1       outputs/auto_improve/final_eval/runs/F1/final.json
         A        outputs/swiftsketch_runs_combo/cond_combo_a1_clipimage/final.json
         C2       outputs/swiftsketch_runs_teacher_ablation/cond_ii_a1_clipimage/final.json
Jobs     prep, then gen.<model>.<seed>: seed 0 of every model first (the main table), then 1, 2
Output   OUT/gen/<model>/unseen800/s<seed>/<class>/<sample>/n<n>_s<seed>{.svg,_w5.png}, OUT/gen/.../scores

Usage:  CUDA_VISIBLE_DEVICES=<uuid> python tools/seen_unseen_swift.py worker
        python3 tools/seen_unseen_swift.py sched        (npalgpu01, setsid nohup; system python is enough)
        python3 tools/seen_unseen_swift.py jobs
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs/seen_unseen_large"
OUT = BASE / "swift"
SRC = BASE / "unseen_data"
DATA = OUT / "data_unseen800"
REFS = OUT / "refs/unseen800"
LIST = OUT / "lists/unseen800.txt"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
CLASSES = ("airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot")
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
MODELS = {
    "public": None,
    "ii500": REPO / "outputs/swiftsketch_runs_3000/cond_ii/final.json",
    "iii500": REPO / "outputs/swiftsketch_runs_3000/cond_iii/final.json",
    "F1": REPO / "outputs/auto_improve/final_eval/runs/F1/final.json",
    "A": REPO / "outputs/swiftsketch_runs_combo/cond_combo_a1_clipimage/final.json",
    "C2": REPO / "outputs/swiftsketch_runs_teacher_ablation/cond_ii_a1_clipimage/final.json",
}
MAX_JOBS = int(os.environ.get("MAX_JOBS", "2"))
YIELD = 3


def jobs():
    return ["prep"] + [f"gen.{m}.{s}" for s in SEEDS for m in MODELS]


def spec(model):
    import swiftsketch_final_eval as base
    return base.PUBLIC if model == "public" else json.loads(MODELS[model].read_text())


def rows():
    return [line.split() for line in LIST.read_text().splitlines() if line.strip()]


def prep(base):
    LIST.parent.mkdir(parents=True, exist_ok=True)
    found = [(c, p.name) for c in CLASSES for p in sorted((SRC / c).glob(f"{c}_*.npz"),
                                                             key=lambda p: int(p.stem.rsplit("_", 1)[1]))]
    if len(found) != 800:
        raise SystemExit(f"{len(found)} Unseen images, not 800")
    base.write_list(LIST, found)
    base.run([PY, "tools/swiftsketch_features_add.py", LIST, SRC, DATA])
    base.run([PY, "tools/swiftsketch_eval.py", "refs", LIST, DATA, REFS])


def gen(base, model, seed):
    s = spec(model)
    out = OUT / "gen" / model / "unseen800" / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "generation.json"
    before = len(json.loads(rec.read_text())["batches"]) if rec.exists() else 0
    base.run([PY, "-m", "ncond.generate_n", "--model", s["diffusion"], "--refine", s["refine"],
              "--cut_from", s["cut_from"], "--list", LIST, "--data_root", DATA,
              "--n", *NS, "--seeds", seed, "--batch", 24, "--out", out], base.SS)
    record = json.loads(rec.read_text())
    if len(record["batches"]) > before:
        record.setdefault("gpus", []).append({"batches_from": before, "host": os.uname().nodename,
                                              "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "model": base.gpu_name()})
        rec.write_text(json.dumps(record, indent=1))
    tags = [f"n{n}_s{seed}" for n in NS]
    for tag in tags:
        base.redraw(out, rows(), tag)
    base.run([PY, "tools/swiftsketch_eval.py", "score", out, LIST, REFS, "--tags", *tags, *[t + "_w5" for t in tags]])


def worker():
    sys.path.insert(0, str(REPO / "tools"))
    import swiftsketch_final_eval as base

    marks, claims, failed = OUT / "marks", OUT / "claims", OUT / "failed"
    for d in (marks, claims, failed):
        d.mkdir(parents=True, exist_ok=True)
    done_here = 0
    while done_here < MAX_JOBS:
        if (OUT / "STOP").exists():
            base.log("STOP file")
            return 0
        todo = [j for j in jobs() if not (marks / f"{j}.done").exists() and not (failed / j).exists()]
        if not todo:
            base.log("ALL DONE")
            return 0
        ready = [j for j in todo if j == "prep" or (marks / "prep.done").exists()]
        job = None
        for j in ready:
            try:
                (claims / j).mkdir()
            except FileExistsError:
                continue
            (claims / j / "who.json").write_text(json.dumps({"host": os.uname().nodename, "pid": os.getpid(),
                                                             "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}))
            job = j
            break
        if job is None:
            base.log("nothing to claim")
            return 0
        base.log(f"JOB {job}")
        try:
            kind, *rest = job.split(".")
            if kind == "prep":
                prep(base)
            else:
                gen(base, rest[0], int(rest[1]))
            (marks / f"{job}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            base.log(f"DONE {job}")
            done_here += 1
        except SystemExit as e:
            if e.code != YIELD:
                (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e.code}\n")
                base.log(f"FAILED {job}: {e.code}")
            raise
        except Exception as e:
            (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e!r}\n")
            base.log(f"FAILED {job}: {e!r}")
            raise
        finally:
            shutil.rmtree(claims / job, ignore_errors=True)
    base.log(f"{MAX_JOBS} jobs done here; the GPU is given back")
    return 0


# ---------------------------------------------------------------- scheduler (system python, npalgpu01)
POOL = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
RESERVE = BASE / "v2_seen/dist/reserve"
LOCK = BASE / "gpu.lock"
INTERVAL, STREAK, MAX_TOTAL = 300, 3, 10
ME = os.environ.get("USER", "takei")


def now():
    return time.strftime("%m-%d %H:%M:%S")


def event(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(OUT / "events.txt", "a") as f:
        f.write(line + "\n")


def ssh(host, cmd, timeout=60):
    try:
        return subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                              capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return None


def scan(hosts):
    """uuid -> (used MiB, set of owners)"""
    cmd = ('nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ===; '
           'nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | '
           'while IFS=", " read -r u p; do echo "$u $(ps -o user= -p $p 2>/dev/null || echo ?)"; done')
    gpus = {}
    for h in hosts:
        out = ssh(h, cmd)
        if out is None:
            continue
        top, _, apps = out.partition("===")
        for line in top.splitlines():
            if line.startswith("GPU-"):
                u, m = [x.strip() for x in line.split(",")]
                gpus[u] = [int(m), set()]
        for line in apps.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in gpus:
                gpus[parts[0]][1].add(parts[1])
    return gpus


BORROW = OUT / "borrow"   # 12/4: one GPU taken from the V2 runs (dist/reserve/<uuid>, the V2 worker
                          # exits after its run); the jobs here use it until all are done


def borrowed():
    try:
        return BORROW.read_text().split()[0]
    except (OSError, IndexError):
        return ""


def recent_v2_start(uuid, minutes=15):
    """True if the V2 scheduler started a worker on this GPU in the last minutes (v2_seen/dist/sched.events)."""
    limit = time.time() - minutes * 60
    year = time.strftime("%Y")
    try:
        lines = (BASE / "v2_seen/dist/sched.events").read_text().splitlines()[-200:]
    except OSError:
        return True
    for line in lines:
        if "WORKER_START" in line and uuid in line:
            t = time.mktime(time.strptime(f"{year}-{line[:14]}", "%Y-%m-%d %H:%M:%S"))
            if t >= limit:
                return True
    return False


def still_free(host, uuid):
    """A fresh look at one GPU: under 1 GiB and no compute process of anyone (me included)."""
    out = ssh(host, f"nvidia-smi -i {uuid} --query-gpu=memory.used --format=csv,noheader,nounits; "
                    f"nvidia-smi -i {uuid} --query-compute-apps=pid --format=csv,noheader")
    if not out:
        return False
    lines = [x.strip() for x in out.splitlines() if x.strip()]
    return lines[0].isdigit() and int(lines[0]) < 1024 and len(lines) == 1


BIG = ("A6000", "RTX6000Ada", "A5000")


def move_borrow(pool, gpus, alive, left, last):
    """12/4: the borrowed GPU was taken by another user 3 times (15:09, 15:29, 16:10), each time found only
    at the 3-hourly check. If another user is on it while no worker of mine runs there, borrow another GPU
    that a V2 worker of mine uses (A6000 first; reserve, so the V2 worker exits after its current run).
    Returns the GPU it last could not replace (to log that only once)."""
    b = borrowed()
    if not b or alive or not left:
        return None
    others = gpus.get(b, [0, set()])[1] - {ME}
    if not others:
        return None
    vacate = BASE / "v2_seen/dist/vacate"
    cands = [(h, u, m) for h, u, m, *_ in pool if m in BIG and u != b and gpus.get(u, [0, set()])[1] == {ME}
             and not (RESERVE / u).exists() and not (vacate / u).exists()]
    if not cands:
        if last != b:
            event(f"BORROW_WAIT {b} has {','.join(sorted(others))}; no GPU of my V2 runs to borrow instead")
        return b
    h, u, m = sorted(cands, key=lambda r: BIG.index(r[2]))[0]
    (RESERVE / u).touch()
    BORROW.write_text(u + "\n")
    (RESERVE / b).unlink(missing_ok=True)
    msg = (f"BORROW moved: {b} ({','.join(sorted(others))}) -> {u} ({h} {m}); the V2 worker there exits after its run")
    event(msg)
    with open(BASE / "v2_seen/dist/sched.events", "a") as f:
        f.write(f"{now()} RESERVE {u} for the SwiftSketch Unseen jobs (moved automatically from {b}, "
                f"now used by another user; its reserve removed)\n")
    return None


def sched():
    import fcntl

    pool = [line.split() for line in POOL.read_text().splitlines() if line.strip() and not line.startswith("#")]
    hosts = sorted({h for h, *_ in pool})
    streak = {}
    moved = None
    state = OUT / "worker.run"
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    event(f"SCHEDULER start pid={os.getpid()} streak={STREAK} max_jobs={MAX_JOBS}")
    while True:
        if (OUT / "STOP").exists():
            event("STOP file; scheduler exits (a running worker finishes its job)")
            return
        marks = OUT / "marks"
        left = [j for j in jobs() if not (marks / f"{j}.done").exists() and not (OUT / "failed" / j).exists()]
        gpus = scan(hosts)
        alive = False
        if state.exists():
            host, pid, uuid = state.read_text().split()[:3]
            alive = (ssh(host, f"ps -o user= -p {pid}") or "").strip() == ME
            if alive:
                others = gpus.get(uuid, [0, set()])[1] - {ME}
                if others:
                    event(f"SHARED {host} {uuid} {','.join(sorted(others))} (the worker yields before its next step)")
            else:
                event(f"WORKER_END {host} pid={pid}")
                state.unlink()
                if uuid != borrowed() or not left:
                    (RESERVE / uuid).unlink(missing_ok=True)   # the GPU goes back to the V2 runs
                for c in (OUT / "claims").glob("*"):   # a worker that is gone leaves its claim
                    shutil.rmtree(c, ignore_errors=True)
        moved = move_borrow(pool, gpus, alive, left, moved)
        if not left and not alive:
            if borrowed():
                (RESERVE / borrowed()).unlink(missing_ok=True)
                event(f"BORROW end: {borrowed()} back to the V2 runs")
                BORROW.unlink(missing_ok=True)
            event("ALL DONE" if not any((OUT / "failed").glob("*")) else
                  f"ALL DONE except failed: {' '.join(p.name for p in (OUT / 'failed').glob('*'))}")
            return
        for h, u, *_ in pool:
            used, owners = gpus.get(u, [None, {"?"}])
            free = (used is not None and used < 1024 and not owners
                    and (u == borrowed() or not (RESERVE / u).exists()))
            streak[u] = streak.get(u, 0) + 1 if free else 0
        mine = {u for u, (_m, o) in gpus.items() if ME in o} | {p.name for p in RESERVE.glob("GPU-*")}
        if not alive and left and len(mine) < MAX_TOTAL:
            with open(LOCK, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for h, u, *_ in sorted(pool, key=lambda r: r[1] != borrowed()):
                    if streak.get(u, 0) < (1 if u == borrowed() else STREAK):
                        continue
                    # 12/4: the scan above is from before the lock; the V2 scheduler may have just started a
                    # worker here (its python takes a while to show on the GPU). Look again under the lock.
                    if recent_v2_start(u) or not still_free(h, u):
                        streak[u] = 0
                        continue
                    (RESERVE / u).touch()   # the V2 scheduler leaves a reserved GPU alone
                    log = OUT / "logs" / f"{h}_{u[4:12]}_{int(time.time())}.log"
                    # 12/4: "cd X && A & echo" put the whole list in the background, so ssh waited for the
                    # worker and timed out (LAUNCH_ERROR '' while the worker ran); cd first, then the job.
                    pid = (ssh(h, f"cd {REPO} || exit 1; CUDA_VISIBLE_DEVICES={u} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                                  f"MAX_JOBS={MAX_JOBS} setsid nohup {PY} tools/seen_unseen_swift.py worker "
                                  f">> {log} 2>&1 < /dev/null & echo $!") or "").strip()
                    if pid.isdigit():
                        state.write_text(f"{h} {pid} {u}\n")
                        event(f"START {h} {u} pid={pid} (my GPUs {len(mine) + 1}/{MAX_TOTAL}, jobs left {len(left)})")
                        streak[u] = 0
                    else:
                        (RESERVE / u).unlink(missing_ok=True)
                        event(f"LAUNCH_ERROR {h} {u} {pid!r}")
                    break
        done = sum(1 for j in jobs() if (marks / f"{j}.done").exists())
        with open(OUT / "STATUS", "w") as f:
            f.write(f"{now()} done={done}/{len(jobs())} worker={'yes' if state.exists() else 'no'} "
                    f"failed={len(list((OUT / 'failed').glob('*')))}\n")
        # 12/4: a borrowed GPU is free only for the moment between the V2 worker leaving and someone else coming
        # (twice taken by another user within the 5 minutes); while waiting for it, look every 20 s
        waiting = borrowed() and not state.exists() and left
        time.sleep(20 if waiting else INTERVAL)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "worker":
        sys.exit(worker())
    elif cmd == "sched":
        OUT.mkdir(parents=True, exist_ok=True)
        sched()
    elif cmd == "jobs":
        print("\n".join(jobs()))
    else:
        raise SystemExit(__doc__)
