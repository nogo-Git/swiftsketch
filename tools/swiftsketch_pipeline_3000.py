"""tools/swiftsketch_pipeline.py with the teachers of 500 images per class (3,000), into
outputs/swiftsketch_runs_3000/<cond>/; everything else as the runs of (ii) / (iii) with 1,200
images (public weights, diffusion 10,000 steps with the validation of 5K and 10K, the step
fixed at 10K, refinement network 10,000 steps, the same lr, batch, seed and n table).

    cond_ii    ControlSketch teacher, lists/cs_3000_same_as_v2.txt, data root cs_teacher
    cond_iii   V2 teacher, lists/v2_3000_final.txt, data root v2_teacher_3000_final (the 162
               remade images link to v2_teacher_remake; v2_teacher still holds their old
               teachers, so it must not be used)

cond_iii first builds the data cache alone (ncond/data_build_n.py, the arguments of the
training), then checks every npz of the list against v2_teacher_3000_final/manifest.json
(sha256 of the file, which holds svg_16s / 24s / 32s; the same list) and only then trains
(stage data_checked, the result in <cond>/manifest_check.json). On a mismatch it writes
<cond>/MANIFEST_MISMATCH.txt and outputs/swiftsketch_runs_3000/STOP (the scheduler stops, no
worker is started again) and exits 1.

Whether a process on the GPU is someone else's is decided by UID (tools/gpu_owner.py), also inside
the training (ncond/uid_check.py), so a failed user-name lookup does not make the worker leave.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_3000.py COND [UNTIL]
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")  # as the runs of 1,200 (read by the module on import)
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import gpu_owner  # noqa: E402
import swiftsketch_pipeline as base  # noqa: E402

# the GPU check by UID (tools/gpu_owner.py): before every stage here, and every 50 training steps
# in the training modules, run through ncond/uid_check.py
base.other_users_on = gpu_owner.other_users_on
UID_CHECKED = ("ncond.train_n", "ncond.train_refine_n", "ncond.train_n_wpoints")
_base_run = base.run


def _run_uid(cmd, cwd):
    cmd = [str(c) for c in cmd]
    if "-m" in cmd and cmd[cmd.index("-m") + 1] in UID_CHECKED:
        i = cmd.index("-m") + 1
        cmd[i:i + 1] = ["ncond.uid_check", cmd[i]]
    return _base_run(cmd, cwd)


base.run = _run_uid
base.RUNS = REPO / "outputs/swiftsketch_runs_3000"
V2_FINAL = base.DATA / "v2_teacher_3000_final"
base.CONDITIONS = {
    "cond_ii": {"list": base.DATA / "lists/cs_3000_same_as_v2.txt", "root": base.DATA / "cs_teacher",
                "keys": base.KEYS3, "n_values": [16, 24, 32], "cut_from": 0},
    "cond_iii": {"list": base.DATA / "lists/v2_3000_final.txt", "root": V2_FINAL,
                 "keys": base.KEYS3, "n_values": [16, 24, 32], "cut_from": 0},
}
MANIFESTS = {"cond_iii": V2_FINAL / "manifest.json"}


def check_manifest(cond):
    """{"ok": bool, ...}: every npz of the list against the manifest"""
    cfg = base.CONDITIONS[cond]
    manifest = json.loads(MANIFESTS[cond].read_text())
    rows = [line.split() for line in cfg["list"].read_text().splitlines() if line.strip()]
    problems, groups = [], {}
    if Path(manifest["list"]).resolve() != cfg["list"].resolve():
        problems.append(f"manifest list {manifest['list']}")
    if len(manifest["files"]) != len(rows):
        problems.append(f"manifest {len(manifest['files'])} files, list {len(rows)}")
    for c, f in rows:
        rec = manifest["files"].get(f"{c}/{f}")
        if rec is None:
            problems.append(f"{c}/{f} not in the manifest")
            continue
        if hashlib.sha256((cfg["root"] / c / f).read_bytes()).hexdigest() != rec["sha256"]:
            problems.append(f"{c}/{f} sha256 differs")
            continue
        groups[rec["group"]] = groups.get(rec["group"], 0) + 1
    return {"ok": not problems, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(cfg["root"]),
            "list": str(cfg["list"]), "images": len(rows), "matched": sum(groups.values()), "groups": groups,
            "problems": problems[:50], "problem_count": len(problems)}


def prepare(cond):
    """the data cache, then the manifest check (cond_iii); before the first training"""
    base_dir = base.RUNS / cond
    stages = base_dir / "stages"
    stages.mkdir(parents=True, exist_ok=True)
    if cond not in MANIFESTS or (stages / "data_checked.done").exists():
        return
    cfg = base.CONDITIONS[cond]
    diff = base_dir / "diffusion"
    (base_dir / "worker.json").write_text(json.dumps({  # as base.main: the scheduler sees this worker alive
        "host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "pid": os.getpid(),
        "start": time.strftime("%Y-%m-%d %H:%M:%S")}))
    base.check_gpu()
    base.run([base.PY, "-m", "ncond.data_build_n", "--save_dir", diff, *base.common(cfg), "--lr", "2e-5",
              "--init_checkpoint", base.PUBLIC_DIFFUSION, "--num_steps", base.MILESTONES[0]], base.SS)
    result = check_manifest(cond)
    (base_dir / "manifest_check.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    base.log(f"MANIFEST {result['matched']}/{result['images']} matched, groups {result['groups']}, "
             f"problems {result['problem_count']}")
    if not result["ok"]:
        (base_dir / "MANIFEST_MISMATCH.txt").write_text("\n".join(result["problems"]) + "\n")
        (base.RUNS / "STOP").write_text(f"{cond}: manifest mismatch {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        raise SystemExit(f"{cond}: the data differ from {MANIFESTS[cond]}; stopped before training")
    (stages / "data_checked.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    base.log("STAGE data_checked done")


if __name__ == "__main__":
    prepare(sys.argv[1])
    sys.exit(base.main())
