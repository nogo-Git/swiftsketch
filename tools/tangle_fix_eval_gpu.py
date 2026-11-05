"""GPU part of the task-6 evaluation under the same GPU rules as the generation.

Steps: for each condition, Recognition ("rec") and DreamSim / MS-SSIM ("per") of
tools/tangle_fix_eval.py, one step at a time.
Before each step the GPU is (re)checked; a GPU is used only if it is on the latest pass
list, free (no compute process, < 1 GiB) on two checks 30 s apart, and — when the
SwiftSketch training is waiting for a GPU — an A4000. A4000 are preferred. If another
user's process appears on the GPU in use, the step in progress is finished and the next
step goes to another GPU. Only one GPU is used. Log: outputs/tangle_fix/analysis/gpu_eval.log;
own PID in outputs/tangle_fix/analysis/gpu_eval.pid.

Usage: python tools/tangle_fix_eval_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tangle_fix_sched as S  # noqa: E402

A = ROOT / "outputs/tangle_fix/analysis"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
CONDS = ["v2", "cov_inst", "orient_init", "cov_orient"]
ME = os.environ.get("USER", "takei")


def log(msg):
    with open(A / "gpu_eval.log", "a") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")


def pool():
    return sorted((l.split() for l in open(S.PASS) if l.strip() and l.split()[2] in S.ORDER),
                  key=lambda r: (S.ORDER[r[2]], r[0], r[1]))


def free_now(h, u):
    st = S.scan(h)
    if st is None:
        return False
    gpus, procs, _ = st
    return u in gpus and gpus[u][1] < 1024 and not procs.get(u)


def foreign(h, u):
    st = S.scan(h)
    if st is None:
        return True
    return [(pid, user) for pid, user in st[1].get(u, []) if user != ME]


def choose():
    while True:
        waits = S.training_waits()
        for h, u, m in pool():
            if waits and m != "A4000":
                continue
            if free_now(h, u):
                time.sleep(30)
                if free_now(h, u):
                    log(f"GPU {h} {u} {m} (training waits={int(waits)})")
                    return h, u, m
        log("no free GPU; retry in 300 s")
        time.sleep(300)


def main():
    A.mkdir(parents=True, exist_ok=True)
    (A / "gpu_eval.pid").write_text(f"{os.getpid()}\n")
    subprocess.run([PY, str(ROOT / "tools/tangle_fix_eval.py"), "inputs"], cwd=ROOT)
    steps = [(c, st) for c in CONDS for st in ("rec", "per")]
    cur = None
    for c, st in steps:
        if cur is not None:
            h, u, m = cur
            bad = foreign(h, u)
            if bad or (S.training_waits() and m != "A4000"):
                log(f"leave {h} {u}: foreign={bad} training_waits={int(S.training_waits())}")
                cur = None
        if cur is None:
            cur = choose()
        h, u, m = cur
        log(f"RUN {c} {st} on {h} {u} {m}")
        rc = subprocess.run(["ssh", "-o", "BatchMode=yes", h,
                             f"cd {ROOT} && CUDA_VISIBLE_DEVICES={u} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                             f"{PY} tools/tangle_fix_eval.py gpu {c} {st}"],
                            capture_output=True, text=True)
        (A / "gpu_eval_out").mkdir(exist_ok=True)
        (A / "gpu_eval_out" / f"{c}_{st}.log").write_text(rc.stdout + "\n" + rc.stderr)
        log(f"DONE {c} {st} rc={rc.returncode}")
        if rc.returncode != 0:
            log("FAILED; stopping")
            return 1
    log("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
