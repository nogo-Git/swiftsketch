"""Combination: the diffusion model of a diffusion-side fix as it is, and the refinement network trained with
the CLIP image term exactly as cond_iii_refine_clipimage (tools/swiftsketch_pipeline_clip.py,
SwiftSketch/ncond/train_refine_clip.py):

    cond_combo_a1_clipimage      diffusion = (iii) 500 + weighted L_points alpha = 1
                                 (outputs/swiftsketch_runs_wpoints/cond_iii_a1_d4_stroke0.5_norm)
    cond_combo_order_clipimage   diffusion = (iii) 500 + reordered strokes
                                 (outputs/swiftsketch_runs_order/cond_iii_order)

The refinement training data are the diffusion outputs of that diffusion model for every training sample, the
ones its own refinement training used (<src>/refine/diffusion_points.pt), with its data cache (<src>/diffusion)
and its data root / sorting (the reordered run: v2_teacher_3000_ordered, no_sorting). Everything else as
cond_iii_refine_clipimage: CLIP ViT-B/32, 4 augmentations, target image, lambda fixed to the value that run used
(its refine/clip.json, 0.23197, not computed again), from the public refinement model, 10,000 steps, lr 5e-6,
batch 32, the same seed / list / keys. Before training: the npz are checked against the manifest; after the
training starts, its args.json is compared with the source run's refinement args.json and the CLIP image run's
(differences allowed only where intended), RUNS/STOP and exit on a mismatch. Checkpoints every 1,000 steps;
resumed from the last one when started again (train_refine_clip, settings checked against clip.json).

Whether a process on the GPU is someone else's is decided by UID (tools/gpu_owner.py, inside the training
through ncond/uid_check.py; the training saves and exits 3). Into outputs/swiftsketch_runs_combo/<cond>/.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_combo.py COND [UNTIL (ignored)]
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
base.RUNS = OUTPUTS / "swiftsketch_runs_combo"
p3.UID_CHECKED = p3.UID_CHECKED + ("ncond.train_refine_clip",)
CLIP_RUN = OUTPUTS / "swiftsketch_runs_clip/cond_iii_refine_clipimage"
ORDERED = base.DATA / "v2_teacher_3000_ordered"
base.CONDITIONS["cond_iii_order"] = dict(base.CONDITIONS["cond_iii"], root=ORDERED)
p3.MANIFESTS["cond_iii_order"] = ORDERED / "manifest.json"
SOURCES = {  # cond: (source run dir, its condition for the data, sort_by)
    "cond_combo_a1_clipimage": (OUTPUTS / "swiftsketch_runs_wpoints/cond_iii_a1_d4_stroke0.5_norm", "cond_iii",
                                "contour_and_attn"),
    "cond_combo_order_clipimage": (OUTPUTS / "swiftsketch_runs_order/cond_iii_order", "cond_iii_order", "no_sorting"),
}
# args that may differ from the source run's refinement args / from the CLIP image run's
FROM_SOURCE = {"save_dir", "micro_batch"}  # micro_batch: by the GPU (batch 32 the same)
FROM_CLIP = {"save_dir", "micro_batch", "points", "cache_path_dir", "data_root", "sort_by"}


def common(cfg, sort_by):
    args = base.common(cfg)
    i = args.index("--sort_by")
    if args[i + 1] != "contour_and_attn":
        raise SystemExit(f"unexpected --sort_by {args[i + 1]}")
    args[i + 1] = sort_by
    return args


def check_args(run_dir, src):
    """the new args.json against the source refinement's and the CLIP image run's"""
    new = json.loads((run_dir / "refine/args.json").read_text())
    problems = []
    for name, ref, allowed in (("source", src / "refine/args.json", FROM_SOURCE),
                               ("clipimage", CLIP_RUN / "refine/args.json", FROM_CLIP)):
        old = json.loads(ref.read_text())
        for k in sorted(set(new) | set(old)):
            if k not in allowed and new.get(k, "<none>") != old.get(k, "<none>"):
                problems.append(f"{name}: {k} {old.get(k, '<none>')} -> {new.get(k, '<none>')}")
    clip_new = json.loads((run_dir / "refine/clip.json").read_text())
    clip_old = json.loads((CLIP_RUN / "refine/clip.json").read_text())
    if clip_new != clip_old:
        problems.append(f"clip.json {clip_old} -> {clip_new}")
    return problems


def main():
    cond = sys.argv[1]
    if cond not in SOURCES:
        raise SystemExit(f"COND: one of {sorted(SOURCES)}")
    src, data_cond, sort_by = SOURCES[cond]
    clip = json.loads((CLIP_RUN / "refine/clip.json").read_text())
    if clip["clip_target"] != "image":
        raise SystemExit(f"{CLIP_RUN}: not the image target")
    cfg = base.CONDITIONS[data_cond]
    run_dir = base.RUNS / cond
    refine, stages = run_dir / "refine", run_dir / "stages"
    for d in (refine, stages):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "worker.json").write_text(json.dumps({
        "host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "pid": os.getpid(),
        "start": time.strftime("%Y-%m-%d %H:%M:%S")}))
    final = json.loads((src / "final.json").read_text())
    diffusion = Path(final["diffusion"])
    points = src / "refine/diffusion_points.pt"
    for path in (diffusion, points, src / "diffusion/data.pt"):
        if not path.exists():
            raise SystemExit(f"{path} missing")
    if diffusion != src / "milestones/model000010000.pt":
        raise SystemExit(f"{src}: final diffusion {diffusion} is not the 10K milestone")
    (run_dir / "combo_run.json").write_text(json.dumps({
        "source": str(src), "diffusion": str(diffusion), "points": str(points), "data_cache": str(src / "diffusion/data.pt"),
        "data_root": str(cfg["root"]), "sort_by": sort_by, "clip": clip, "clip_from": str(CLIP_RUN / "refine/clip.json"),
        "cut_from": final["cut_from"], "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    def done(stage):
        return (stages / f"{stage}.done").exists()

    def mark(stage):
        (stages / f"{stage}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        base.log(f"STAGE {stage} done")

    if not done("refine"):
        result = p3.check_manifest(data_cond)
        if not result["ok"]:
            raise SystemExit(f"{data_cond}: the data differ from the manifest: {result['problems'][:3]}")
        base.log(f"MANIFEST {result['matched']}/{result['images']} matched, groups {result['groups']}")
        base.check_gpu()
        cmd = [base.PY, "-m", "ncond.train_refine_clip", "--points", points, "--save_dir", refine,
               *common(cfg, sort_by), "--cache_path_dir", src / "diffusion", "--lr", "5e-6",
               "--init_checkpoint", base.PUBLIC_REFINE, "--num_steps", base.REFINE_STEPS,
               "--clip_target", "image", "--clip_lambda", clip["clip_lambda"], "--clip_model", clip["clip_model"],
               "--clip_augs", clip["clip_augs"]]
        if not done("args_checked"):
            # started here (not through base.run) to compare args.json / clip.json as soon as they are written;
            # the UID check wrapper inserted as p3's base.run does
            env_cmd = [str(c) for c in cmd]
            i = env_cmd.index("-m") + 1
            env_cmd[i:i + 1] = ["ncond.uid_check", env_cmd[i]]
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
            problems = check_args(run_dir, src) if (refine / "args.json").exists() and (refine / "clip.json").exists() \
                else ["args.json / clip.json not written"]
            (run_dir / "args_check.json").write_text(json.dumps({"problems": problems,
                                                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
            if problems:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                (base.RUNS / "STOP").write_text(f"{cond}: args check failed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                raise SystemExit(f"{cond}: args differ: {problems[:5]}")
            mark("args_checked")
            rc = proc.wait()
            if rc == base.YIELD:  # someone else on the GPU: saved; started again by the scheduler
                base.log("YIELD")
                sys.exit(base.YIELD)
            if rc:
                raise SystemExit(f"failed ({rc}): {env_cmd}")
        else:
            base.run(cmd, base.SS)
        mark("refine")
    if not done("all"):
        (run_dir / "final.json").write_text(json.dumps({
            "diffusion": str(diffusion), "refine": str(refine / f"model{base.REFINE_STEPS:09d}.pt"),
            "cut_from": final["cut_from"], "chosen_step": 10000}, indent=2))
        mark("all")
    base.log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
