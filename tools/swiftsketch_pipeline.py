"""One fine-tuning condition of SwiftSketch, from the public weights to the refinement
network, as resumable stages (the GPU is $CUDA_VISIBLE_DEVICES, a UUID).

Conditions (outputs/swiftsketch_runs/<cond>/):

    cond_i     ControlSketch teacher, svg_32s only, selection_v2 (1,200); no n table;
               sketches of n strokes are the first n of 32 (--cut_from 32)
    cond_ii    ControlSketch teacher, svg_16s / 24s / 32s, selection_v2, n table
    cond_iii   V2 teacher, svg_16s / 24s / 32s, selection_v2, n table
    cond_ref   ControlSketch teacher, svg_16s / 24s / 32s, lists/cs_ref.txt (the remaining
               images minus validation minus bottom-edge images), n table

Stages (a file stages/<stage>.done each):

    diff_5000 / diff_10000 / diff_20000
               ncond/train_n.py up to that step (lr 2e-5, batch 32 as 16 x 2, save every
               1,000 steps, the latest 2 kept), then the checkpoint is copied to milestones/
    val_5000 / val_10000 / val_20000
               the validation images (lists/validation_120.txt), n = 16 / 24 / 32, seed 0,
               guidance 2.5, the milestone with the public refinement network (the same
               for every condition and step), scored by tools/swiftsketch_eval.py
    choose     the step with the highest mean F4 over n = 16 / 24 / 32 (ties: the
               earlier step), or $FIXED_STEP when set -> chosen.json (the scores of every
               milestone kept)
    points     the diffusion output of the chosen milestone for every training sample
    refine     ncond/train_refine_n.py from the public refinement network, 10,000 steps
               (lr 5e-6 as the public args, batch 32 as 16 x 2)

With UNTIL (a milestone step), the worker stops after val_<UNTIL> (exit 0); the scheduler
moves all conditions to 5K, then all to 10K, ... (UNTIL 20000 or none: to the end).

$LAST_STEP (default 20000) drops the milestones above it (10000: 5K and 10K only). On an
RTX A5000 (24 GB) the micro-batch is 8 (8 x 4 per update of 32; elsewhere 16 x 2): the
update is the same, and a run may resume on the other kind of GPU.

A training stage that yields (another user on the GPU, or STOP) makes this worker exit
with 3; before the other stages the GPU is checked as well. Run again, it continues with
the first stage not done (training resumes from its latest checkpoint).

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline.py COND [UNTIL]
"""

import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402

PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
SS = REPO / "SwiftSketch"
DATA = REPO / "outputs/swiftsketch_data"
RUNS = REPO / "outputs/swiftsketch_runs"
VAL_LIST = DATA / "lists/validation_120.txt"
VAL_ROOT = DATA / "validation"
VAL_REFS = REPO / "outputs/swiftsketch_eval/validation_refs"
PUBLIC_DIFFUSION = SS / "save/sketch-diffusion/model000450000.pt"
PUBLIC_REFINE = SS / "save/refinement-network/model000430000.pt"
LAST_STEP = int(os.environ.get("LAST_STEP", 20000))
FIXED_STEP = int(os.environ.get("FIXED_STEP", 0))
MILESTONES = tuple(m for m in (5000, 10000, 20000) if m <= LAST_STEP)
REFINE_STEPS = 10000
KEYS3 = ["svg_16s", "svg_24s", "svg_32s"]
CONDITIONS = {
    "cond_i": {"list": DATA / "lists/cs_1200_v2.txt", "root": DATA / "cs_teacher", "keys": ["svg_32s"],
               "n_values": [], "cut_from": 32},
    "cond_ii": {"list": DATA / "lists/cs_1200_v2.txt", "root": DATA / "cs_teacher", "keys": KEYS3,
                "n_values": [16, 24, 32], "cut_from": 0},
    "cond_iii": {"list": DATA / "lists/v2_1200_v2.txt", "root": DATA / "v2_teacher", "keys": KEYS3,
                 "n_values": [16, 24, 32], "cut_from": 0},
    "cond_ref": {"list": DATA / "lists/cs_ref.txt", "root": DATA / "cs_teacher", "keys": KEYS3,
                 "n_values": [16, 24, 32], "cut_from": 0},
}
YIELD = 3


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def micro_batch():
    rows = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True).stdout.splitlines()
    name = next(r.split(",", 1)[1] for r in rows if r.startswith(os.environ["CUDA_VISIBLE_DEVICES"]))
    return "8" if "A5000" in name else "16"


def common(cfg):
    args = ["--list", str(cfg["list"]), "--data_root", str(cfg["root"]), "--keys", *cfg["keys"],
            "--sort_by", "contour_and_attn", "--micro_batch", micro_batch(), "--batch_size", "32",
            "--save_interval", "1000", "--keep_last", "2", "--yield_every", "50", "--loss_every", "50"]
    return args + (["--n_values", *map(str, cfg["n_values"])] if cfg["n_values"] else [])


def run(cmd, cwd):
    log("RUN " + " ".join(map(str, cmd)))
    rc = subprocess.run(list(map(str, cmd)), cwd=cwd).returncode
    if rc == YIELD:
        log("YIELD")
        sys.exit(YIELD)
    if rc:
        raise SystemExit(f"failed ({rc}): {cmd}")


def check_gpu():
    others = other_users_on(os.environ["CUDA_VISIBLE_DEVICES"])
    if others:
        log(f"YIELD other users on the GPU: {','.join(others)}")
        sys.exit(YIELD)


def main():
    cond = sys.argv[1]
    until = int(sys.argv[2]) if len(sys.argv) > 2 else MILESTONES[-1]
    cfg = CONDITIONS[cond]
    base = RUNS / cond
    diff, refine, miles, stages = base / "diffusion", base / "refine", base / "milestones", base / "stages"
    for d in (diff, refine, miles, stages):
        d.mkdir(parents=True, exist_ok=True)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    (base / "worker.json").write_text(json.dumps({
        "host": os.uname().nodename, "gpu": gpu, "pid": os.getpid(), "start": time.strftime("%Y-%m-%d %H:%M:%S")}))

    def done(stage):
        return (stages / f"{stage}.done").exists()

    def mark(stage):
        (stages / f"{stage}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        log(f"STAGE {stage} done")

    for step in MILESTONES:
        if step > until:
            log(f"UNTIL {until} reached")
            return 0
        if not done(f"diff_{step}"):
            check_gpu()
            run([PY, "-m", "ncond.train_n", "--save_dir", diff, *common(cfg), "--lr", "2e-5",
                 "--init_checkpoint", PUBLIC_DIFFUSION, "--num_steps", step], SS)
            ckpt = diff / f"model{step:09d}.pt"
            if not ckpt.exists():
                raise SystemExit(f"{ckpt} missing")
            shutil.copy2(ckpt, miles / ckpt.name)
            shutil.copy2(diff / "args.json", miles / "args.json")
            mark(f"diff_{step}")
        if not done(f"val_{step}"):
            check_gpu()
            out = base / "val" / str(step)
            run([PY, "-m", "ncond.generate_n", "--model", miles / f"model{step:09d}.pt", "--refine", PUBLIC_REFINE,
                 "--cut_from", cfg["cut_from"], "--list", VAL_LIST, "--data_root", VAL_ROOT, "--n", 16, 24, 32,
                 "--seeds", 0, "--out", out], SS)
            run([PY, "tools/swiftsketch_eval.py", "score", out, VAL_LIST, VAL_REFS], REPO)
            mark(f"val_{step}")

    if not done("choose"):
        scores = {}
        for step in MILESTONES:
            summary = json.loads((base / "val" / str(step) / "scores/summary.json").read_text())
            scores[step] = {"F4_mean": st.mean(summary[f"n{n}_s0"]["F4"] for n in (16, 24, 32)), **summary}
        best = FIXED_STEP or max(MILESTONES, key=lambda s: (round(scores[s]["F4_mean"], 6), -s))
        (base / "chosen.json").write_text(json.dumps({
            "rule": f"fixed step {FIXED_STEP} for every condition" if FIXED_STEP else
                    "highest mean F4 over n = 16 / 24 / 32 on the validation images (ties: earlier step)",
            "chosen_step": best, "scores": scores}, indent=2))
        mark("choose")
    best = json.loads((base / "chosen.json").read_text())["chosen_step"]

    points = refine / "diffusion_points.pt"
    if not done("points"):
        check_gpu()
        run([PY, "-m", "ncond.generate_n", "--model", miles / f"model{best:09d}.pt", "--points_from",
             diff / "data.pt", "--points_out", points, "--points_seed", 0], SS)
        mark("points")
    if not done("refine"):
        check_gpu()
        run([PY, "-m", "ncond.train_refine_n", "--points", points, "--save_dir", refine, *common(cfg),
             "--cache_path_dir", diff, "--lr", "5e-6", "--init_checkpoint", PUBLIC_REFINE,
             "--num_steps", REFINE_STEPS], SS)
        mark("refine")
    if not done("all"):
        (base / "final.json").write_text(json.dumps({
            "diffusion": str(miles / f"model{best:09d}.pt"), "refine": str(refine / f"model{REFINE_STEPS:09d}.pt"),
            "cut_from": cfg["cut_from"], "chosen_step": best}, indent=2))
        mark("all")
    log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
