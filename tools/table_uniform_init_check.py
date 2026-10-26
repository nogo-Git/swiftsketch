"""Table-uniform up to the initial placement, on the CPU, for the 50 evaluation images.

Runs the path of object_sketching_table_uniform.py as far as the renderer
(get_target and load_renderer of object_sketching.py: the element targets, the
cached SAM3 masks, the duplicate merge, the weights and the stroke allocation)
and stops before the diffusion model is loaded. The arguments are run_one's of
ControlSketch/run_v2_chain.sh in mode d0b, beta 0.5, seed 0.

SAM3 is not run here: an element whose mask the cache does not hold is recorded
under "missing_masks" (the run then has the outline only, and must not be used).

One JSON per image and n under OUT/init_check/n<n>/<sample>.json; an existing
JSON is skipped, so the script resumes where it stopped.

Usage (no GPU):
  CUDA_VISIBLE_DEVICES= python tools/table_uniform_init_check.py [--n 16 32]
"""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CS = REPO / "ControlSketch"
OUT = REPO / "outputs/table_uniform"
SAMPLES = REPO / "SDXL_samples"
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower", "guitar", "horse",
           "house", "rabbit", "teapot")
SAM3_PYTHON = "/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python"
ELEMENTS = Path.home() / "sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"


def run_one_args(target, object_name, n, output_dir, run_name, cache_dir):
    """run_v2_chain.sh run_one, mode d0b, beta 0.5, seed 0 (common + semantic)."""
    common = ["--target", str(target), "--output_dir", str(output_dir), "--wandb_name", run_name,
              "--num_strokes", str(n), "--seed", "0", "--object_name", object_name,
              "--save_svg_in_dict", "0", "--annotate_clip_score", "0"]
    semantic = ["--semantic_parts", "auto", "--semantic_segmenter", "sam3",
                "--sam3_python", SAM3_PYTHON, "--sam3_confidence_threshold", "0.3",
                "--semantic_fallback", "error", "--geo_anchor_weight", "0", "--geo_hold", "0.2",
                "--element_candidates", "commonsketch", "--candidate_filter", "all", "--use_caption", "false",
                "--element_source", "all", "--weight_source", "table", "--instance_floor", "per_element",
                "--outline_budget_ratio", "0.5", "--union_area_check", "true", "--duplicate_mask_iou", "0.9",
                "--commonsketch_elements_path", str(ELEMENTS), "--cache_dir", str(cache_dir)]
    return common + ["--init_placement", "semantic"] + semantic


class _NoSegmenter:
    """Stands in for SAM3: records what would have been segmented."""

    def __init__(self, missing):
        self.missing = missing

    def segment_parts_detailed(self, parts, **kwargs):
        self.missing.extend(parts)
        raise RuntimeError(f"not in the cache, SAM3 not run here: {parts}")


def check_one(target, object_name, n):
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    import object_sketching_table_uniform  # noqa: F401  (applies the table-uniform patches)
    import semantic_pipeline
    import config
    import object_sketching

    missing = []
    semantic_pipeline._make_segmenter = lambda args, device: _NoSegmenter(missing)
    sample = target.stem
    run_name = f"{sample}_{n}_strokes_TU_n{n}_s0"
    output_dir = OUT / "init_check" / f"n{n}" / "runs" / object_name
    sys.argv = ["object_sketching.py"] + run_one_args(
        target, object_name, n, output_dir, run_name, OUT / "runs/_semantic_cache")
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        args = config.parse_arguments()
        inputs, mask = object_sketching.get_target(args)
        renderer = object_sketching.load_renderer(args, inputs, mask)
    rows = object_sketching.effective_parts(renderer, True)
    info = getattr(renderer, "semantic_cache_info", {}) or {}
    elements = [row for row in rows if row["name"] != "outline"]
    return {
        "sample": sample, "class": object_name, "n": n,
        "device": str(args.device),
        "parts_text": renderer.semantic_parts_text,
        "weights_text": renderer.semantic_weights_text,
        "K": len(elements),
        "effective_parts": rows,
        # gamma relative to the outline (the 3.0 factor cancels in the coverage term)
        "gamma": {row["name"]: row["reference_weight"] / 3.0 for row in rows},
        "n_strokes": {row["name"]: row["n_strokes"] for row in rows},
        "duplicates_removed": info.get("duplicates_removed", []),
        "sam_dropped_parts": info.get("sam_dropped_parts", []),
        "missing_masks": missing,
        "log_tail": [line for line in log.getvalue().splitlines()
                     if line.startswith(("[semantic", "[table_uniform]"))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--only", default="", help="one sample id, for a test")
    opts = parser.parse_args()
    for n in opts.n:
        for object_name in CLASSES:
            for target in sorted((SAMPLES / object_name).glob("*.npz")):
                if opts.only and target.stem != opts.only:
                    continue
                out = OUT / "init_check" / f"n{n}" / f"{target.stem}.json"
                if out.is_file():
                    continue
                result = check_one(target, object_name, n)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.rename(out)
                print(f"{n} {target.stem} K={result['K']} strokes={result['n_strokes']} "
                      f"missing={result['missing_masks']}", flush=True)


if __name__ == "__main__":
    main()
