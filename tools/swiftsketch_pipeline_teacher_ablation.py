"""Teacher ablation: the ControlSketch teacher of (ii) 500 with the measures of A
(tools/swiftsketch_pipeline_combo.py), to compare the teachers with the same measures on both:

    cond_ii_refine_clipimage   C1: the diffusion model of (ii) 500 as it is
                               (outputs/swiftsketch_runs_3000/cond_ii/milestones/model000010000.pt), the refinement
                               trained with the CLIP image term on its diffusion outputs
                               (cond_ii/refine/diffusion_points.pt, its data cache)
    cond_ii_a1_clipimage       C2: the diffusion model trained again on the (ii) 500 teacher (lists/cs_3000_same_as_v2.txt,
                               cs_teacher) with the weighted L_points of the (iii) alpha = 1 run
                               (ncond/train_n_wpoints.py, the values of swiftsketch_runs_wpoints/
                               cond_iii_a1_d4_stroke0.5_norm/diffusion/wpoints.json: contours v2_3000_final, i.e. the
                               SAM 3 element contours of the same images, d 4 px, stroke mode, frac 0.5, alpha 1, the
                               weights' mean 1 per sample), everything else as that run (public weights, 5K and 10K with
                               the validation, the step fixed at 10K, lr 2e-5, batch 32, seed, sort_by contour_and_attn;
                               the data cache of (ii) 500 linked as the wpoints runs do); then its diffusion outputs of the
                               training samples (stage points) and the refinement with the CLIP image term on them

The refinement of both: as cond_iii_refine_clipimage (ViT-B/32, 4 augmentations, target image, lambda fixed to the
value of its refine/clip.json, 0.23197, from the public refinement network, 10,000 steps, lr 5e-6, batch 32, the same
seed / keys / sorting), the list and data root of (ii).

Checks: C2's diffusion arguments are parsed before its training (ncond.train_n_wpoints's own parser, CPU) and
compared with those of the (iii) alpha = 1 diffusion (differences allowed: save_dir, list, data_root, micro_batch,
num_steps), its weights with that run's wpoints.json; on a mismatch RUNS/STOP and exit before training. The refinement
args.json / clip.json are compared as soon as they are written (as the combination runs): C1 with the refinement of
(ii) 500 and with the CLIP image run; C2 with C1 (only its own diffusion outputs differ) and with the CLIP image run.
Checkpoints every 1,000 steps; started again, a training resumes from the last one.

Whether a process on the GPU is someone else's is decided by UID (tools/gpu_owner.py, inside the training through
ncond/uid_check.py; the training saves and exits 3). Into outputs/swiftsketch_runs_teacher_ablation/<cond>/.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_teacher_ablation.py COND [UNTIL]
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
import swiftsketch_pipeline_combo as cb  # noqa: E402  (UID_CHECKED with ncond.train_refine_clip)

p3 = cb.p3
base = p3.base
OUTPUTS = REPO / "outputs"
RUNS_3000 = OUTPUTS / "swiftsketch_runs_3000"
base.RUNS = OUTPUTS / "swiftsketch_runs_teacher_ablation"
CLIP_RUN = cb.CLIP_RUN
A1_RUN = OUTPUTS / "swiftsketch_runs_wpoints/cond_iii_a1_d4_stroke0.5_norm"
C1, C2 = "cond_ii_refine_clipimage", "cond_ii_a1_clipimage"
CONDS = (C1, C2)
# args that may differ
DIFF_FROM_A1 = {"save_dir", "list", "data_root", "micro_batch", "num_steps"}
C1_FROM_SOURCE = {"save_dir", "micro_batch"}
FROM_CLIP = {"save_dir", "micro_batch", "points", "cache_path_dir", "list", "data_root"}
C2_FROM_C1 = {"save_dir", "micro_batch", "points", "cache_path_dir"}
_run = base.run


class BeforeRefine(Exception):
    """base.main reached its plain refinement stage (replaced by the CLIP one here)"""


def compare(new, old, allowed, name):
    return [f"{name}: {k} {old.get(k, '<none>')} -> {new.get(k, '<none>')}" for k in sorted(set(new) | set(old))
            if k not in allowed and new.get(k, "<none>") != old.get(k, "<none>")]


def stop(cond, why):
    (base.RUNS / "STOP").write_text(f"{cond}: {why} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    raise SystemExit(f"{cond}: {why}")


def parsed_diffusion_args(cmd):
    """the args.json train_n_wpoints would write for cmd (its own parser, no GPU), and its weight options"""
    s = [str(c) for c in cmd]
    argv = s[s.index("-m") + 2:]
    code = ("import json, sys\nfrom ncond import train_n_wpoints as t\n"
            "mine, rest = t.split_args(sys.argv[1:])\nsys.argv = [sys.argv[0]] + rest\n"
            "print(json.dumps({'args': vars(t.base.parse()), 'mine': vars(mine)}))")
    out = subprocess.run([base.PY, "-c", code, *argv], cwd=base.SS, capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if out.returncode:
        raise SystemExit(f"parsing the diffusion args failed: {out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def diffusion_stages(cond):
    """C2: base.main (5K, val, 10K, val, choose, points) with train_n_wpoints, stopped before its plain refinement"""
    wp = json.loads((A1_RUN / "diffusion/wpoints.json").read_text())
    base.CONDITIONS[cond] = dict(base.CONDITIONS["cond_ii"])
    run_dir = base.RUNS / cond
    diff = run_dir / "diffusion"
    diff.mkdir(parents=True, exist_ok=True)
    cache, source = diff / "data.pt", RUNS_3000 / "cond_ii/diffusion/data.pt"
    if not cache.exists():
        if not source.exists():
            raise SystemExit(f"{source} missing")
        cache.symlink_to(source)
    (run_dir / "wpoints.json").write_text(json.dumps(
        {"teacher": "cond_ii", **wp, "weights_from": str(A1_RUN / "diffusion/wpoints.json"), "data_cache": str(source),
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    def run(cmd, cwd):
        cmd = [str(c) for c in cmd]
        if "ncond.train_refine_n" in cmd:
            raise BeforeRefine
        if "ncond.train_n" in cmd:
            cmd[cmd.index("ncond.train_n")] = "ncond.train_n_wpoints"
            cmd += ["--points_contours", wp["points_contours"], "--points_d", wp["points_d"],
                    "--points_alpha", wp["points_alpha"], "--points_mode", wp["points_mode"],
                    "--points_frac", wp["points_frac"], "--points_norm", wp["points_norm"]]
            cmd = [str(c) for c in cmd]
            parsed = parsed_diffusion_args(cmd)
            ref = json.loads((A1_RUN / "diffusion/args.json").read_text())
            problems = compare(parsed["args"], ref, DIFF_FROM_A1, "alpha1 diffusion")
            if parsed["mine"] != wp:
                problems.append(f"weights {wp} -> {parsed['mine']}")
            expect = {"list": str(base.CONDITIONS[cond]["list"]), "data_root": str(base.CONDITIONS[cond]["root"])}
            problems += [f"{k} {parsed['args'][k]}, expected {v}" for k, v in expect.items() if parsed["args"][k] != v]
            (run_dir / "diffusion_args_check.json").write_text(json.dumps(
                {"problems": problems, "differences": {k: [ref.get(k), parsed["args"].get(k)] for k in DIFF_FROM_A1
                                                       if ref.get(k) != parsed["args"].get(k)},
                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, ensure_ascii=False))
            if problems:
                stop(cond, f"diffusion args differ from the alpha = 1 run: {problems[:5]}")
            base.log(f"DIFFUSION ARGS checked against {A1_RUN.name}: 0 problems")
        return _run(cmd, cwd)

    base.run = run
    try:
        rc = base.main()  # UNTIL reached (exit 0), or the plain refinement reached
        return rc, False
    except BeforeRefine:
        return 0, True
    finally:
        base.run = _run


def clip_refine(cond, run_dir, points, cache_dir, refs, cfg):
    """the CLIP image refinement (as cb.main), args.json / clip.json compared with refs [(name, run dir, allowed)]"""
    clip = json.loads((CLIP_RUN / "refine/clip.json").read_text())
    if clip["clip_target"] != "image":
        raise SystemExit(f"{CLIP_RUN}: not the image target")
    refine, stages = run_dir / "refine", run_dir / "stages"
    refine.mkdir(parents=True, exist_ok=True)
    cmd = [base.PY, "-m", "ncond.train_refine_clip", "--points", points, "--save_dir", refine,
           *cb.common(cfg, "contour_and_attn"), "--cache_path_dir", cache_dir, "--lr", "5e-6",
           "--init_checkpoint", base.PUBLIC_REFINE, "--num_steps", base.REFINE_STEPS,
           "--clip_target", "image", "--clip_lambda", clip["clip_lambda"], "--clip_model", clip["clip_model"],
           "--clip_augs", clip["clip_augs"]]
    if (stages / "args_checked.done").exists():
        base.run(cmd, base.SS)
        return
    env_cmd = [str(c) for c in cmd]
    i = env_cmd.index("-m") + 1
    env_cmd[i:i + 1] = ["ncond.uid_check", env_cmd[i]]
    base.check_gpu()
    base.log("RUN " + " ".join(env_cmd))
    proc = subprocess.Popen(env_cmd, cwd=base.SS)
    t0 = time.time()
    while not ((refine / "args.json").exists() and (refine / "clip.json").exists()):
        if proc.poll() is not None or time.time() - t0 > 1800:
            break
        time.sleep(5)
    if proc.poll() == base.YIELD and not (refine / "clip.json").exists():
        base.log("YIELD")
        sys.exit(base.YIELD)
    problems = []
    if (refine / "args.json").exists() and (refine / "clip.json").exists():
        new = json.loads((refine / "args.json").read_text())
        for name, ref_dir, allowed in refs:
            problems += compare(new, json.loads((ref_dir / "refine/args.json").read_text()), allowed, name)
        if json.loads((refine / "clip.json").read_text()) != json.loads((CLIP_RUN / "refine/clip.json").read_text()):
            problems.append("clip.json differs from the CLIP image run's")
    else:
        problems.append("args.json / clip.json not written")
    (run_dir / "args_check.json").write_text(json.dumps(
        {"problems": problems, "against": [str(r[1]) for r in refs], "time": time.strftime("%Y-%m-%d %H:%M:%S")},
        indent=2))
    if problems:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        stop(cond, f"refinement args differ: {problems[:5]}")
    (stages / "args_checked.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    base.log("STAGE args_checked done")
    rc = proc.wait()
    if rc == base.YIELD:
        base.log("YIELD")
        sys.exit(base.YIELD)
    if rc:
        raise SystemExit(f"failed ({rc}): {env_cmd}")


def main():
    cond = sys.argv[1]
    if cond not in CONDS:
        raise SystemExit(f"COND: one of {CONDS}")
    cfg = base.CONDITIONS["cond_ii"]
    run_dir = base.RUNS / cond
    stages = run_dir / "stages"
    stages.mkdir(parents=True, exist_ok=True)
    (run_dir / "worker.json").write_text(json.dumps({
        "host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "pid": os.getpid(),
        "start": time.strftime("%Y-%m-%d %H:%M:%S")}))

    def done(stage):
        return (stages / f"{stage}.done").exists()

    def mark(stage):
        (stages / f"{stage}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        base.log(f"STAGE {stage} done")

    if cond == C1:
        src = RUNS_3000 / "cond_ii"
        final = json.loads((src / "final.json").read_text())
        diffusion, points, cache_dir = Path(final["diffusion"]), src / "refine/diffusion_points.pt", src / "diffusion"
        if diffusion != src / "milestones/model000010000.pt":
            raise SystemExit(f"{src}: final diffusion {diffusion} is not the 10K milestone")
        refs = [("(ii) 500 refinement", src, C1_FROM_SOURCE), ("clipimage", CLIP_RUN, FROM_CLIP)]
    else:
        if not done("points"):
            rc, reached = diffusion_stages(cond)
            if not reached:
                return rc  # UNTIL reached: started again by the scheduler for the next milestone
        diffusion = run_dir / "milestones/model000010000.pt"
        points, cache_dir = run_dir / "refine/diffusion_points.pt", run_dir / "diffusion"
        if not (base.RUNS / C1 / "refine/args.json").exists():
            raise SystemExit(f"{C1} refine/args.json missing (C2's refinement is compared with it)")
        refs = [("C1", base.RUNS / C1, C2_FROM_C1), ("clipimage", CLIP_RUN, FROM_CLIP)]
    for path in (diffusion, points, cache_dir / "data.pt"):
        if not path.exists():
            raise SystemExit(f"{path} missing")
    (run_dir / "teacher_ablation_run.json").write_text(json.dumps({
        "teacher": "cond_ii", "diffusion": str(diffusion), "points": str(points), "data_cache": str(cache_dir / "data.pt"),
        "list": str(cfg["list"]), "data_root": str(cfg["root"]), "clip": json.loads((CLIP_RUN / "refine/clip.json").read_text()),
        "refs": [str(r[1]) for r in refs], "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    if not done("refine"):
        clip_refine(cond, run_dir, points, cache_dir, refs, cfg)
        mark("refine")
    if not done("all"):
        (run_dir / "final.json").write_text(json.dumps({
            "diffusion": str(diffusion), "refine": str(run_dir / f"refine/model{base.REFINE_STEPS:09d}.pt"),
            "cut_from": cfg["cut_from"], "chosen_step": 10000}, indent=2))
        mark("all")
    base.log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
