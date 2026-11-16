"""(ii) / (iii) with 3,000 images and the weighted L_points (ncond/train_n_wpoints.py).

As tools/swiftsketch_pipeline_3000.py (the same lists, roots, steps, lr, batch, seed, validation,
the step fixed at 10K, the refinement network unchanged), but the diffusion model is trained by
ncond/train_n_wpoints.py with the contours of tools/points_weight.py (contours_v2_3000_final:
the same images for both teachers). Conditions are named
    <cond_ii|cond_iii>_a<ALPHA>_d<D>_<stroke<FRAC>|point>_<norm|raw>
    e.g. cond_iii_a1_d4_stroke0.5_norm (the stroke mode, FRAC 0.5, the weights' mean 1 per sample),
         cond_iii_a3_d4_point_raw (per control point, not normalized)
into outputs/swiftsketch_runs_wpoints/<cond>/. The data cache of the 3,000-image run of the same
teacher (outputs/swiftsketch_runs_3000/<cond_ii|cond_iii>/diffusion/data.pt, the same list, root,
keys and settings) is linked into the new diffusion directory, so the data is not built again
(about 1.5 h saved) and the points / refine stages find it there as usual. For cond_iii the
npz are checked against v2_teacher_3000_final/manifest.json before the training.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_wpoints.py COND [UNTIL]
"""

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_pipeline_3000 as p3  # noqa: E402

base = p3.base
RUNS_3000 = base.RUNS
base.RUNS = REPO / "outputs/swiftsketch_runs_wpoints"
CONTOURS = "v2_3000_final"
_run = base.run


def parse(cond):
    """(teacher, alpha, d, mode, frac, norm)"""
    m = re.fullmatch(r"(cond_ii|cond_iii)_a([\d.]+)_d([\d.]+)_(?:stroke([\d.]+)|(point))_(norm|raw)", cond)
    if not m:
        raise SystemExit(f"{cond}: expected <cond_ii|cond_iii>_a<ALPHA>_d<D>_<stroke<FRAC>|point>_<norm|raw>")
    mode = "point" if m.group(5) else "stroke"
    frac = float(m.group(4)) if mode == "stroke" else 0.5
    return m.group(1), float(m.group(2)), float(m.group(3)), mode, frac, int(m.group(6) == "norm")


def main():
    cond = sys.argv[1]
    teacher, alpha, d, mode, frac, norm = parse(cond)
    base.CONDITIONS[cond] = dict(base.CONDITIONS[teacher])
    if teacher in p3.MANIFESTS:
        result = p3.check_manifest(teacher)
        if not result["ok"]:
            raise SystemExit(f"{teacher}: the data differ from the manifest: {result['problems'][:3]}")
        p3.base.log(f"MANIFEST {result['matched']}/{result['images']} matched, groups {result['groups']}")
    diff = base.RUNS / cond / "diffusion"
    diff.mkdir(parents=True, exist_ok=True)
    cache = diff / "data.pt"
    source = RUNS_3000 / teacher / "diffusion/data.pt"
    if not cache.exists():
        if not source.exists():
            raise SystemExit(f"{source} missing (the 3,000-image run of {teacher} builds it)")
        cache.symlink_to(source)
    (base.RUNS / cond / "wpoints.json").write_text(json.dumps(
        {"teacher": teacher, "alpha": alpha, "d": d, "mode": mode, "frac": frac, "norm": norm,
         "contours": CONTOURS, "data_cache": str(source),
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    def run(cmd, cwd):
        cmd = list(cmd)
        if "ncond.train_n" in map(str, cmd):
            i = [str(c) for c in cmd].index("ncond.train_n")
            cmd[i] = "ncond.train_n_wpoints"
            cmd += ["--points_contours", CONTOURS, "--points_d", d, "--points_alpha", alpha, "--points_mode", mode,
                    "--points_frac", frac, "--points_norm", norm]
        return _run(cmd, cwd)

    base.run = run
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
