"""Scheduler of the contour-term runs (tools/swiftsketch_pipeline_dice.py: D1 = (iii) 500 + lambda L_comp, D2 = (iii) 500
+ lambda L_dice in the diffusion training, the refinement as (iii) 500), as
tools/swiftsketch_train_sched_teacher_ablation.py: every 300 s a scan over ssh of the 48 GB GPUs of the passed list
(outputs/swiftsketch_data/pool_48gb.txt, not npalgpu03), a GPU is free after two scans in a row with no compute
process of anyone and < 1 GiB used (Ada, then A6000); D1 and D2 start at once (two GPUs); a worker takes its
diffusion to 5K and its validation, then (started again) to 10K, the points and the refinement; a worker that
yields (someone else on the GPU: it saves and exits 3) is started again on the next free GPU.

GPUs: at most TOTAL (10) with my other jobs (the runs and evaluations counted by
tools/swiftsketch_train_sched_teacher_ablation.other_gpus, the teacher ablation runs and their evaluation, and the
evaluation of these runs final_dice).

When both are done it starts the evaluation (tools/swiftsketch_final_eval_dice.py sched, detached) and exits.
RUNS/STOP stops the scheduler (workers are not touched). Events: RUNS/sched.events; a line per scan: RUNS/sched.log.
Hosts listed in EXCLUDE (outputs/swiftsketch_runs_dice/excluded_hosts.txt, a host per line, "#" comments), read at
every scan, are left out of the pool as well (no new worker on them; one running there is not touched).
Hosts listed in INCLUDE (outputs/swiftsketch_runs_dice/included_hosts.txt, same format, read at every scan) are taken
back although in t3.EXCLUDED_HOSTS (npalgpu03 from 2026-11-20); only their GPUs of the passed list, and EXCLUDE wins.

Usage (through ssh, so it runs in the ssh session's scope):
    ssh npalgpu01 "cd REPO; setsid nohup python tools/swiftsketch_train_sched_dice.py >> outputs/swiftsketch_runs_dice/sched.out 2>&1 < /dev/null &"
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_train_sched_3000 as t3  # noqa: E402
import swiftsketch_train_sched_wpoints as tw  # noqa: E402
import swiftsketch_train_sched_order as to  # noqa: E402
import swiftsketch_train_sched_clip as tc  # noqa: E402
import swiftsketch_train_sched_combo as tcb  # noqa: E402
import swiftsketch_train_sched_teacher_ablation as tta  # noqa: E402

base = t3.base
RUNS = REPO / "outputs/swiftsketch_runs_dice"
base.RUNS = RUNS  # base.event writes there
RUNS_3000 = t3.RUNS
EV = REPO / "outputs/swiftsketch_eval"
CONDS = ["cond_iii_d1_comp", "cond_iii_d2_dice"]
TOTAL = 10
EVAL = REPO / "tools/swiftsketch_final_eval_dice.py"
EVAL_OUT = EV / "final_dice"
MILESTONES = t3.MILESTONES
event = base.event
EXCLUDE = RUNS / "excluded_hosts.txt"
INCLUDE = RUNS / "included_hosts.txt"


def hosts_in(path):
    if not path.exists():
        return set()
    return {line.split()[0] for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def excluded_now():
    """t3.EXCLUDED_HOSTS minus the hosts of INCLUDE, plus the hosts of EXCLUDE (both read at every scan)"""
    return (set(t3.EXCLUDED_HOSTS) - hosts_in(INCLUDE)) | hosts_in(EXCLUDE)


def other_gpus(mine):
    """the GPUs of my other jobs (live or kept); mine: 'train' or 'eval' (the jobs of this
    family not counted)"""
    n = sum((RUNS_3000 / c / "worker.json").exists() for c in t3.CONDS)  # not the renamed old cond_iii
    n += sum((tw.RUNS / c / "worker.json").exists() for c in tw.CONDS)
    n += sum((to.RUNS / c / "worker.json").exists() for c in to.CONDS)
    n += sum((tc.RUNS / c / "worker.json").exists() for c in tc.CONDS)
    n += sum((tcb.RUNS / c / "worker.json").exists() for c in tcb.CONDS)
    n += sum((tta.RUNS / c / "worker.json").exists() for c in tta.CONDS)
    n += sum(len(list((EV / e / "workers").glob("*.json")))
             for e in ("final_3000", "final_wpoints", "final_order", "final_clip", "final_combo", "final_teacher_ablation"))
    if mine == "train":
        n += len(list((EVAL_OUT / "workers").glob("*.json")))
    else:
        n += len(list(RUNS.glob("*/worker.json")))
    return n


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    pool_all = t3.rows_of(t3.POOL)
    streak = {u: 0 for _, u in pool_all}
    last = None
    while True:
        if (RUNS / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        skip = excluded_now()
        pool = [r for r in pool_all if r[0] not in skip]
        hosts = sorted({h for h, _ in pool})
        if skip != last:
            for h, u in pool_all:
                if h in skip:
                    streak[u] = 0
            event(f"{'START ' + str(CONDS) + ' ' if last is None else ''}pool {len(pool)} GPUs on {hosts} "
                  f"(excluded hosts {sorted(skip)}), at most {TOTAL} with my other jobs")
            last = skip
        gpus = base.scan(hosts)
        running = {}
        for cond in CONDS:
            wfile = RUNS / cond / "worker.json"
            if wfile.exists():
                try:
                    worker = json.loads(wfile.read_text())
                except (FileNotFoundError, json.JSONDecodeError):  # being rewritten: taken as running this scan
                    running[cond] = {"gpu": ""}
                    continue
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
                out = EVAL_OUT
                out.mkdir(parents=True, exist_ok=True)
                subprocess.run(f"cd {REPO}; setsid nohup {base.PY} {EVAL} sched >> {out}/sched.out 2>&1 < /dev/null &",
                               shell=True)
                event("EVAL_STARTED")
            return 0
        others = other_gpus("train")
        cap = max(0, min(len(CONDS), TOTAL - others))
        target = {c: next((m for m in MILESTONES if not (RUNS / c / f"stages/val_{m}.done").exists()), MILESTONES[-1])
                  for c in CONDS if c not in done}
        rank = {u: next((r for k, r in base.RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        free = [u for _, u in pool if streak[u] >= 2 and u not in {w["gpu"] for w in running.values()}]
        free.sort(key=lambda u: rank[u])
        waiting = [c for c in CONDS if c not in done and c not in running]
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
            t3.ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_pipeline_dice.py "
                         f"{cond} {target[cond]} >> {log} 2>&1 < /dev/null &", timeout=30)
            running[cond] = worker
            streak[uuid] = 0
            waiting.remove(cond)
            event(f"WORKER_START {cond} until {target[cond]} {host} {uuid} {gpus[uuid][1]} "
                  f"(running {len(running)}/{cap}, my other GPUs {others})")
        with (RUNS / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} running={','.join(sorted(running)) or '-'} "
                    f"done={','.join(done) or '-'} next={','.join(f'{c}:{t}' for c, t in target.items())} "
                    f"waiting={','.join(waiting) or '-'} others={others} cap={cap} free={len(free)} free_now={free_now}\n")
        time.sleep(base.INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
