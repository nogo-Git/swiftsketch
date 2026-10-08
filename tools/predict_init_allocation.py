"""Strokes per element at initialization, without running the optimization.

Builds each run exactly as run_v2_chain.sh's d0b mode would (same flags, seed 0,
beta 0.5 unless --beta is given), but stops after Painter.init_image(): the semantic pipeline reads the
cached VLM/SAM3 results, build_semantic_initial_points allocates the strokes,
and object_sketching.effective_parts reports n_strokes per element. Runs on the
CPU. SAM3 is pointed at /bin/false, so a cache miss fails loudly instead of
segmenting again.

Usage:
  python tools/predict_init_allocation.py --cache CACHE_COPY --output OUT.csv \
      [--weight-root TABLE_DIR] [--ns 16 24 32] [--beta 0.5]
"""

import argparse
import contextlib
import csv
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
os.chdir(ROOT / "ControlSketch")

import config  # noqa: E402
import object_sketching  # noqa: E402

SAMPLES = ROOT / "SDXL_samples"
ELEMENTS = Path.home() / "sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
EVAL_IDS = ROOT / "outputs/analysis/v2_d0b_s0_eval/D0b_n16_s0_scores.csv"


def run_args(sample, n, cache, out_dir, weight_root, beta=0.5):
    object_name = sample.rsplit("_", 1)[0]
    argv = [
        "--target", str(SAMPLES / object_name / f"{sample}.npz"),
        "--output_dir", str(out_dir / f"n{n}" / object_name),
        "--wandb_name", f"{sample}_{n}_strokes_predict",
        "--num_strokes", str(n), "--seed", "0", "--object_name", object_name,
        "--save_svg_in_dict", "0", "--annotate_clip_score", "0", "--use_cpu", "1",
        "--init_placement", "semantic",
        # the semantic flags of run_v2_chain.sh (commit 1027039)
        "--semantic_parts", "auto", "--semantic_segmenter", "sam3",
        "--sam3_python", "/bin/false", "--sam3_confidence_threshold", "0.3",
        "--semantic_fallback", "error", "--geo_anchor_weight", "0", "--geo_hold", "0.2",
        "--element_candidates", "commonsketch", "--candidate_filter", "all",
        "--use_caption", "false", "--element_source", "all", "--weight_source", "table",
        "--instance_floor", "per_element", "--outline_budget_ratio", str(beta),
        "--union_area_check", "true", "--duplicate_mask_iou", "0.9",
        "--commonsketch_elements_path", str(ELEMENTS), "--cache_dir", str(cache),
    ]
    if weight_root:
        argv += ["--element_weight_root", str(weight_root)]
    return argv


def predict(argv):
    sys.argv = ["object_sketching.py"] + argv
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        args = config.parse_arguments()
        target, mask = object_sketching.get_target(args)
        renderer = object_sketching.load_renderer(args, target, mask)
        renderer.init_image()
    if "[semantic_cache] hit" not in log.getvalue():
        raise RuntimeError("semantic cache was not hit")
    return object_sketching.effective_parts(renderer, True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="a copy of the semantic cache")
    parser.add_argument("--output", required=True)
    parser.add_argument("--weight-root", default="")
    parser.add_argument("--work-dir", default="/tmp/predict_init_allocation")
    parser.add_argument("--ns", type=int, nargs="+", default=[16, 24, 32])
    parser.add_argument("--beta", type=float, default=0.5, help="outline share")
    args = parser.parse_args(argv)
    samples = [r["sample_id"] for r in csv.DictReader(EVAL_IDS.open())]
    rows = []
    for n in args.ns:
        for sample in samples:
            try:
                parts = predict(run_args(sample, n, args.cache, Path(args.work_dir),
                                       args.weight_root, args.beta))
            except Exception as error:  # recorded, never silently skipped
                print(f"FAIL {sample} n={n}: {error}", flush=True)
                rows.append({"beta": args.beta, "n": n, "image": sample, "element": "", "weight": "",
                             "n_strokes": "", "error": str(error)})
                continue
            for part in parts:
                rows.append({"beta": args.beta, "n": n, "image": sample, "element": part["name"],
                             "weight": part["weight"], "n_strokes": part["n_strokes"], "error": ""})
            print(f"ok {sample} n={n}: " + ", ".join(
                f"{p['name']}={p['n_strokes']}" for p in parts if p["n_strokes"]), flush=True)
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
