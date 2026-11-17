"""(iii) with the teacher's strokes in a fixed order of parts (tools/stroke_order.py), as the
3,000-image (iii) run without weights (tools/swiftsketch_pipeline_3000.py: the same list, steps,
lr, batch, seed, validation, the step fixed at 10K, the refinement network; plain L_points).

    cond_iii_order   lists/v2_3000_final.txt, data root v2_teacher_3000_ordered (the V2 teachers
                     with their SVG paths reordered), --sort_by no_sorting: the data are not sorted
                     again (the other runs use contour_and_attn, which would undo the new order)

Before the first training: the data cache is built (ncond/data_build_n.py), every npz is checked
against v2_teacher_3000_ordered/manifest.json (as the (iii) run), and the cache's points are checked
to be the reordered SVGs' paths in the order of the file (stage order_checked,
<cond>/order_check.json); on a failure RUNS/STOP is written and nothing is trained.

Whether a process on the GPU is someone else's is decided by UID (tools/gpu_owner.py).
Into outputs/swiftsketch_runs_order/<cond>/.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_order.py cond_iii_order [UNTIL]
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
base.RUNS = REPO / "outputs/swiftsketch_runs_order"
ORDERED = base.DATA / "v2_teacher_3000_ordered"
COND = "cond_iii_order"
base.CONDITIONS[COND] = dict(base.CONDITIONS["cond_iii"], root=ORDERED)
p3.MANIFESTS[COND] = ORDERED / "manifest.json"
_common = base.common


def common(cfg):
    args = _common(cfg)
    i = args.index("--sort_by")
    if args[i + 1] != "contour_and_attn":
        raise SystemExit(f"unexpected --sort_by {args[i + 1]}")
    args[i + 1] = "no_sorting"
    return args


base.common = common  # base.main and p3.prepare call base.common


def check_order():
    """the data cache holds the reordered SVGs' paths in the order of the file"""
    import numpy as np
    import torch

    sys.path.insert(0, str(base.SS))
    import utils.sketch_utils as su
    from utils.get_data import normalize_control_points

    cfg = base.CONDITIONS[COND]
    cache = torch.load(base.RUNS / COND / "diffusion/data.pt", map_location="cpu")
    meta = cache["meta"]
    rows = [line.split() for line in cfg["list"].read_text().splitlines() if line.strip()]
    problems, worst = [], 0.0
    if meta["sort_by"] != "no_sorting" or Path(meta["root"]) != ORDERED.resolve():
        problems.append(f"meta {meta}")
    keys = cfg["keys"]
    if len(cache["points"]) != len(rows) * len(keys):
        problems.append(f"{len(cache['points'])} samples")
    for i, (c, f) in enumerate(rows):
        with np.load(ORDERED / c / f, allow_pickle=True) as z:
            for j, key in enumerate(keys):
                k = i * len(keys) + j
                if cache["feature_index"][k] != i:
                    problems.append(f"{c}/{f} {key}: feature index {cache['feature_index'][k]}")
                    continue
                p, size = su.extract_control_points_from_svg(str(z[key]))
                want = normalize_control_points(p * (meta["canvas"][0] / size), meta["canvas"][0], meta["scaling_factor"])
                err = float((cache["points"][k] - want).abs().max())
                worst = max(worst, err)
                if err > 1e-5:
                    problems.append(f"{c}/{f} {key}: max diff {err:.2e}")
    return {"ok": not problems, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": len(cache["points"]),
            "max_abs_diff": worst, "meta": {k: v for k, v in meta.items() if k != "list_sha256"},
            "problems": problems[:50], "problem_count": len(problems)}


def main():
    cond = sys.argv[1]
    if cond != COND:
        raise SystemExit(f"usage: {sys.argv[0]} {COND} [UNTIL]")
    p3.prepare(cond)
    stages = base.RUNS / cond / "stages"
    if not (stages / "order_checked.done").exists():
        result = check_order()
        (base.RUNS / cond / "order_check.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        base.log(f"ORDER {result['samples']} samples, max diff {result['max_abs_diff']:.1e}, "
                 f"problems {result['problem_count']}")
        if not result["ok"]:
            (base.RUNS / "STOP").write_text(f"{cond}: order check failed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            raise SystemExit(f"{cond}: the data cache is not the reordered teachers; stopped before training")
        (stages / "order_checked.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        base.log("STAGE order_checked done")
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
