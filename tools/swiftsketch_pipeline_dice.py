"""(iii) 500 with a contour term on the predicted sketch in the diffusion training (ncond/train_n_dice.py).

    cond_iii_d1_comp   D1: L_points + 0.2 L_raster + lambda L_comp  (the smooth recall of the element contours C)
    cond_iii_d2_dice   D2: L_points + 0.2 L_raster + lambda L_dice  (Dice of D and T, T from outline | C)
lambda from outputs/dice_loss/lambda.json (tools/dice_loss_check.py: 0.3 x the 0.2 L_raster of the first 10 batches
over the term's mean, per mode), fixed; the targets outputs/dice_loss/targets_v2_3000_final.npz
(tools/dice_targets.py). L_points unweighted.

Everything else as the (iii) alpha = 1 run (tools/swiftsketch_pipeline_wpoints.py, cond_iii_a1_d4_stroke0.5_norm):
the list lists/v2_3000_final.txt and v2_teacher_3000_final (checked against its manifest), the public diffusion
model, 5K -> validation -> 10K -> validation, the step fixed at 10K, lr 2e-5, batch 32, seed 20, sort_by
contour_and_attn, the data cache of (iii) 500 linked; then the diffusion outputs of the training samples (stage
points) and the refinement network as (iii) 500 (LPIPS only, from the public refinement network, 10,000 steps).

Check: before each diffusion training its arguments are parsed (ncond.train_n_dice's own parser, CPU) and compared
with those of the (iii) alpha = 1 diffusion (differences allowed: save_dir, micro_batch, num_steps), the contour
options with lambda.json; on a mismatch RUNS/STOP and exit before training. Checkpoints every 1,000 steps; started
again, a training resumes from the last one. Whether a process on the GPU is someone else's is decided by UID
(ncond/uid_check_dice.py inside the training, the training saves and exits 3).
Into outputs/swiftsketch_runs_dice/<cond>/.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_dice.py COND [UNTIL]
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
import swiftsketch_pipeline_3000 as p3  # noqa: E402

base = p3.base
OUTPUTS = REPO / "outputs"
RUNS_3000 = OUTPUTS / "swiftsketch_runs_3000"
base.RUNS = OUTPUTS / "swiftsketch_runs_dice"
A1_RUN = OUTPUTS / "swiftsketch_runs_wpoints/cond_iii_a1_d4_stroke0.5_norm"
LAMBDA = OUTPUTS / "dice_loss/lambda.json"
TARGETS = "v2_3000_final"
MODES = {"cond_iii_d1_comp": "comp", "cond_iii_d2_dice": "dice"}
DIFF_FROM_A1 = {"save_dir", "micro_batch", "num_steps"}
_run = base.run


def stop(cond, why):
    (base.RUNS / "STOP").write_text(f"{cond}: {why} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    raise SystemExit(f"{cond}: {why}")


def compare(new, old, allowed, name):
    return [f"{name}: {k} {old.get(k, '<none>')} -> {new.get(k, '<none>')}" for k in sorted(set(new) | set(old))
            if k not in allowed and new.get(k, "<none>") != old.get(k, "<none>")]


def parsed_args(cmd):
    """the args.json and contour options train_n_dice would use for cmd (its own parser, no GPU)"""
    s = [str(c) for c in cmd]
    argv = s[s.index("ncond.train_n_dice") + 1:]
    code = ("import json, sys\nfrom ncond import train_n_dice as t\n"
            "mine, rest = t.split_args(sys.argv[1:])\nsys.argv = [sys.argv[0]] + rest\n"
            "print(json.dumps({'args': vars(t.base.parse()), 'mine': vars(mine)}))")
    out = subprocess.run([base.PY, "-c", code, *argv], cwd=base.SS, capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if out.returncode:
        raise SystemExit(f"parsing the diffusion args failed: {out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    cond = sys.argv[1]
    if cond not in MODES:
        raise SystemExit(f"{cond}: one of {sorted(MODES)}")
    mode = MODES[cond]
    lam = json.loads(LAMBDA.read_text())["lambda"][mode]
    base.CONDITIONS[cond] = dict(base.CONDITIONS["cond_iii"])
    result = p3.check_manifest("cond_iii")
    if not result["ok"]:
        raise SystemExit(f"cond_iii: the data differ from the manifest: {result['problems'][:3]}")
    base.log(f"MANIFEST {result['matched']}/{result['images']} matched, groups {result['groups']}")
    run_dir = base.RUNS / cond
    diff = run_dir / "diffusion"
    diff.mkdir(parents=True, exist_ok=True)
    cache, source = diff / "data.pt", RUNS_3000 / "cond_iii/diffusion/data.pt"
    if not cache.exists():
        if not source.exists():
            raise SystemExit(f"{source} missing")
        cache.symlink_to(source)
    record = {"mode": mode, "lambda": lam, "targets": TARGETS, "lambda_from": str(LAMBDA), "data_cache": str(source)}
    old = run_dir / "dice.json"
    if old.exists():
        prev = json.loads(old.read_text())
        if any(prev.get(k) != v for k, v in record.items()):
            stop(cond, f"dice.json differs: {prev} vs {record}")
    old.write_text(json.dumps({**record, "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    def run(cmd, cwd):
        cmd = [str(c) for c in cmd]
        if "ncond.train_n" in cmd:
            i = cmd.index("ncond.train_n")
            cmd[i:i + 1] = ["ncond.uid_check_dice", "ncond.train_n_dice"]
            cmd += ["--contour_mode", mode, "--contour_lambda", repr(lam), "--contour_targets", TARGETS]
            parsed = parsed_args(cmd)
            ref = json.loads((A1_RUN / "diffusion/args.json").read_text())
            problems = compare(parsed["args"], ref, DIFF_FROM_A1, "alpha1 diffusion")
            want = {"contour_mode": mode, "contour_lambda": lam, "contour_targets": TARGETS}
            if parsed["mine"] != want:
                problems.append(f"contour options {parsed['mine']}, expected {want}")
            (run_dir / "diffusion_args_check.json").write_text(json.dumps(
                {"problems": problems, "differences": {k: [ref.get(k), parsed["args"].get(k)] for k in DIFF_FROM_A1
                                                       if ref.get(k) != parsed["args"].get(k)},
                 "contour": parsed["mine"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, ensure_ascii=False))
            if problems:
                stop(cond, f"diffusion args differ from the alpha = 1 run: {problems[:5]}")
            base.log(f"DIFFUSION ARGS checked against {A1_RUN.name}: 0 problems; contour {mode}, lambda {lam}")
        return _run(cmd, cwd)

    base.run = run
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
