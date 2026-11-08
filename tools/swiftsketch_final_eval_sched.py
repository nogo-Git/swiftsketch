"""Scheduler of the final evaluation (workers of tools/swiftsketch_final_eval.py).

Every INTERVAL s (300) it scans the GPUs of outputs/swiftsketch_data/pool_train.txt (RTX
6000 Ada, A6000, A5000 of the passed GPUs); a GPU is free after two scans in a row with no
compute process of anyone and < 1 GiB used. It starts workers on free GPUs (Ada first,
then A6000, then A5000), at most MAX_WORKERS (4) at once and no more than the jobs left
(before prep is done: prep only; when only the latency is left: an Ada only). Workers
record themselves in OUT/workers/<uuid>.json; a claim (OUT/claims/<job>) whose worker
process is gone is released, so a job that yielded continues on the next worker. Workers
check the GPU themselves and leave when someone else's process appears.

When every job is done it runs tools/swiftsketch_final_summary.py and exits; when the
jobs left have all failed (OUT/failed) it exits. Events: OUT/sched.events; a line per
scan: OUT/sched.log; OUT/STOP stops the scheduler and the workers (after their job).

Usage: setsid nohup python tools/swiftsketch_final_eval_sched.py [--trial] >> OUT/sched.out 2>&1 < /dev/null &
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from swiftsketch_final_eval import Ctx  # noqa: E402
from swiftsketch_train_sched import RANK, scan, ssh  # noqa: E402

POOL = REPO / "outputs/swiftsketch_data/pool_train.txt"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 4))
INTERVAL = int(os.environ.get("INTERVAL", 300))


def gone(record):
    """True: the process is gone; None: unknown"""
    text = ssh(record["host"], f"ps -o cmd= -p {record['pid']}; true")
    return None if text is None else "swiftsketch_final_eval" not in text


def main():
    trial = "--trial" in sys.argv[1:]
    ctx = Ctx(trial)
    out = ctx.out
    for d in ("marks", "claims", "workers", "failed"):
        (out / d).mkdir(parents=True, exist_ok=True)

    def event(msg):
        with (out / "sched.events").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")

    pool = [line.split() for line in POOL.read_text().splitlines() if line.strip()]
    hosts = sorted({h for h, _ in pool})
    streak = {u: 0 for _, u in pool}
    launched = {}  # uuid -> time, until the worker writes its record
    event(f"START {'trial ' if trial else ''}pool {len(pool)} GPUs, max {MAX_WORKERS} workers")
    while True:
        if (out / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        workers = {}
        for path in (out / "workers").glob("*.json"):
            record = json.loads(path.read_text())
            if gone(record):
                path.unlink(missing_ok=True)
                event(f"WORKER_GONE {record['host']} {record['gpu']}")
            else:
                workers[record["gpu"]] = record
        for claim in (out / "claims").iterdir():
            who = claim / "who.json"
            if who.exists() and gone(json.loads(who.read_text())):
                shutil.rmtree(claim, ignore_errors=True)
                event(f"CLAIM_RELEASED {claim.name}")
        launched = {u: t for u, t in launched.items() if u not in workers and time.time() - t < 600}
        done = {j for j in ctx.jobs() if (out / "marks" / f"{j}.done").exists()}
        failed = {p.name for p in (out / "failed").iterdir()}
        left = [j for j in ctx.jobs() if j not in done and j not in failed]
        if not left and not workers:
            if failed:
                event(f"FAILED jobs {sorted(failed)}; scheduler exits")
                return 1
            event("ALL_DONE; summary")
            with (out / "summary.log").open("a") as f:
                rc = subprocess.run([PY, "tools/swiftsketch_final_summary.py", *(["--trial"] if trial else [])],
                                    cwd=REPO, stdout=f, stderr=f).returncode
            event(f"SUMMARY {'done' if rc == 0 else f'failed ({rc})'}; scheduler exits")
            return rc
        ready = left if "prep" in done else [j for j in left if j == "prep"]
        gpus = scan(hosts)
        rank = {u: next((r for k, r in RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        busy = set(workers) | set(launched)
        free = sorted((u for _, u in pool if streak[u] >= 2 and u not in busy), key=lambda u: rank[u])
        if ready == ["latency"]:
            free = [u for u in free if "Ada" in gpus[u][1]]
        while free and len(busy) < min(MAX_WORKERS, len(ready)):
            uuid = free.pop(0)
            host = gpus[uuid][0]
            ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {PY} tools/swiftsketch_final_eval.py worker"
                      f"{' --trial' if trial else ''} >> {out}/worker_{host}_{uuid[:12]}.log 2>&1 < /dev/null &", timeout=30)
            launched[uuid] = time.time()
            busy.add(uuid)
            streak[uuid] = 0
            event(f"WORKER_START {host} {uuid} {gpus[uuid][1]} (workers {len(busy)}/{MAX_WORKERS}, jobs left {len(ready)})")
        with (out / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} workers={len(busy)} done={len(done)}/{len(ctx.jobs())} "
                    f"left={len(left)} failed={len(failed)} free_now={free_now}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
