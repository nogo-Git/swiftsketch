"""(iii) 500 with a CLIP term in the refinement training only (SwiftSketch/ncond/train_refine_clip.py).

The diffusion model is that of (iii) 500 as it is (outputs/swiftsketch_runs_3000/cond_iii/milestones/
model000010000.pt); its diffusion outputs of the training samples (refine/diffusion_points.pt) and
its data cache (diffusion/data.pt) are read from there. The refinement network is trained as that of
(iii) 500 (from the public one, 10,000 steps, lr 5e-6, batch 32, the same seed, list, keys and
sorting) with L = LPIPS term + lambda * (1 - cos(CLIP ViT-B/32(aug(render)), e)):

    cond_iii_refine_cliptext    e = the text feature of "a sketch of a {class}"
    cond_iii_refine_clipimage   e = the image feature of the input photo

lambda per target from outputs/refine_clip/lambda.json (tools/refine_clip_check.py lambda: the CLIP
term about 0.3 x the LPIPS term over the first 100 batches). Before the training the npz are checked
against v2_teacher_3000_final/manifest.json. Stages refine and all (final.json as the other runs).
Whether a process on the GPU is someone else's is decided by UID (tools/gpu_owner.py, also inside the
training through ncond/uid_check.py). Into outputs/swiftsketch_runs_clip/<cond>/.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_clip.py COND [UNTIL (ignored)]
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_pipeline_3000 as p3  # noqa: E402

base = p3.base
RUN3 = base.RUNS / "cond_iii"
base.RUNS = REPO / "outputs/swiftsketch_runs_clip"
p3.UID_CHECKED = p3.UID_CHECKED + ("ncond.train_refine_clip",)
LAMBDA = REPO / "outputs/refine_clip/lambda.json"
TARGETS = {"cond_iii_refine_cliptext": "text", "cond_iii_refine_clipimage": "image"}


def main():
    cond = sys.argv[1]
    if cond not in TARGETS:
        raise SystemExit(f"COND: one of {sorted(TARGETS)}")
    target = TARGETS[cond]
    lam = json.loads(LAMBDA.read_text())["lambda"][target]
    cfg = base.CONDITIONS["cond_iii"]
    run_dir = base.RUNS / cond
    refine, stages = run_dir / "refine", run_dir / "stages"
    for d in (refine, stages):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "worker.json").write_text(json.dumps({
        "host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "pid": os.getpid(),
        "start": time.strftime("%Y-%m-%d %H:%M:%S")}))
    diffusion = RUN3 / "milestones/model000010000.pt"
    points = RUN3 / "refine/diffusion_points.pt"
    for path in (diffusion, points, RUN3 / "diffusion/data.pt"):
        if not path.exists():
            raise SystemExit(f"{path} missing")
    (run_dir / "clip_run.json").write_text(json.dumps({
        "target": target, "lambda": lam, "lambda_from": str(LAMBDA), "diffusion": str(diffusion), "points": str(points),
        "data_cache": str(RUN3 / "diffusion/data.pt"), "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    def done(stage):
        return (stages / f"{stage}.done").exists()

    def mark(stage):
        (stages / f"{stage}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        base.log(f"STAGE {stage} done")

    if not done("refine"):
        result = p3.check_manifest("cond_iii")
        if not result["ok"]:
            raise SystemExit(f"cond_iii: the data differ from the manifest: {result['problems'][:3]}")
        base.log(f"MANIFEST {result['matched']}/{result['images']} matched, groups {result['groups']}")
        base.check_gpu()
        base.run([base.PY, "-m", "ncond.train_refine_clip", "--points", points, "--save_dir", refine, *base.common(cfg),
                  "--cache_path_dir", RUN3 / "diffusion", "--lr", "5e-6", "--init_checkpoint", base.PUBLIC_REFINE,
                  "--num_steps", base.REFINE_STEPS, "--clip_target", target, "--clip_lambda", lam], base.SS)
        mark("refine")
    if not done("all"):
        (run_dir / "final.json").write_text(json.dumps({
            "diffusion": str(diffusion), "refine": str(refine / f"model{base.REFINE_STEPS:09d}.pt"),
            "cut_from": cfg["cut_from"], "chosen_step": 10000}, indent=2))
        mark("all")
    base.log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
