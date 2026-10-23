"""Compare cached loss edges with foreground TEED edges, on CPU by default.

Run with conda run -n mysketch_env python tools/measure_edge_coverage.py.
Existing config.npy files are trusted local run outputs (NumPy pickle format).
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.transform import resize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_analysis_common import DEFAULT_EVAL, DEFAULT_RUNS, discover_runs, write_csv


def align_probability(probability, size, config):
    """Apply get_target/cut_and_resize's crop, resize and center placement."""
    height, width = size
    if probability.shape != size:
        # Precomputed maps were saved at 256px; preserve continuous intensities.
        probability = np.asarray(Image.fromarray(probability.astype(np.float32)).resize(
            (width, height), Image.Resampling.BILINEAR))
    if "obj_bb" not in config:
        return probability
    x0, x1, y0, y1 = map(int, config["obj_bb"])
    new_h, new_w = int(config["new_height"]), int(config["new_width"])
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            and 0 < new_h <= height and 0 < new_w <= width):
        raise ValueError("Invalid saved reframe geometry")
    cropped = resize(probability[y0:y1, x0:x1], (new_h, new_w))
    result = np.zeros(size, dtype=probability.dtype)
    start_x, start_y = width // 2 - new_w // 2, height // 2 - new_h // 2
    result[start_y:start_y + new_h, start_x:start_x + new_w] = cropped
    return result


def measure(layer1, probability, foreground, sigma=4.0, threshold=0.25):
    if sigma < 0 or not 0 <= threshold <= 1:
        raise ValueError("sigma must be non-negative and threshold in [0, 1]")
    if layer1.shape != probability.shape or foreground.shape != layer1.shape:
        raise ValueError("Layer, probability and foreground shapes must agree")
    edge = (probability > threshold) & foreground.astype(bool)
    band = (
        distance_transform_edt(~layer1.astype(bool)) <= sigma
        if layer1.any() else np.zeros_like(layer1, dtype=bool)
    )
    count = int(edge.sum())
    covered = int((edge & band).sum())
    return {"n_edge_px": count, "n_covered_px": covered,
            "coverage": covered / count if count else "",
            "n_layer1_px": int(layer1.sum())}


def load_foreground(cache_path, run_dir, size):
    with np.load(cache_path / "masks.npz", allow_pickle=False) as masks:
        names = list(masks["names"].astype(str))
        # Part unions omit uncovered foreground: use only an explicit outline.
        if "outline" in names:
            foreground = masks[f"mask_{names.index('outline'):04d}"] > 0
        else:
            with Image.open(run_dir / "mask.png") as image:
                foreground = np.asarray(image.convert("L")) >= 128
    if foreground.shape != size:
        raise ValueError(f"Foreground {foreground.shape} != reference {size}: {run_dir}")
    return foreground


def teed_inference(args):
    # Task 0-b explicitly permits a read-only import of evaluator inference.
    # Disable bytecode writes so the external repository stays read-only.
    sys.dont_write_bytecode = True
    path = args.eval_root.expanduser() / "generate_teed_inputs.py"
    spec = importlib.util.spec_from_file_location("measurement_teed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repo = args.teed_repo.expanduser()
    weights = args.teed_weights or repo / "checkpoints/BIPED/5/5_model.pth"
    model = module.load_official_teed(repo, weights, args.device)
    return module, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--edge-source", choices=("precomputed", "teed"), default="precomputed")
    parser.add_argument("--edge-dir", type=Path, default=DEFAULT_EVAL / "teed_images")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--teed-repo", type=Path, default=Path.home() / "sketch/TEED")
    parser.add_argument("--teed-weights", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "scores")
    args = parser.parse_args()
    if args.sigma < 0 or not 0 <= args.threshold <= 1:
        parser.error("sigma must be non-negative and threshold in [0, 1]")
    runs = discover_runs(args.runs_root)
    cache_dir = args.cache_dir or args.runs_root / "cache"
    inference = teed_inference(args) if args.edge_source == "teed" else None
    rows, reframed = [], 0
    for (class_name, sample_id), run in sorted(runs.items()):
        cache_path = cache_dir / run["cache_hash"]
        # Measure the actual legacy baseline, never pick a new layer variant.
        with np.load(cache_path / "reference.npz", allow_pickle=False) as reference:
            layer1 = reference["edge_mask"].astype(bool)
        run_dir = run["run_dirs"][0]
        config_path = run_dir / "config.npy"
        if not config_path.is_file():
            raise FileNotFoundError(f"Need saved coordinate transform: {config_path}")
        config = np.load(config_path, allow_pickle=True).item()
        reframed += "obj_bb" in config
        foreground = load_foreground(cache_path, run_dir, layer1.shape)
        if inference is None:
            edge_path = args.edge_dir.expanduser() / class_name / f"{sample_id}_teed.png"
            with Image.open(edge_path) as image:
                probability = 1.0 - np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        else:
            module, model = inference
            with Image.open(run_dir / "input.png") as image:
                probability = module.normalize_probability(module.infer_fused_probability(model, image, args.device))
        probability = align_probability(probability, layer1.shape, config)
        rows.append({
            "class_name": class_name, "sample_id": sample_id,
            "cache_hash": run["cache_hash"], "sigma": args.sigma,
            "threshold": args.threshold,
            **measure(layer1, probability, foreground, args.sigma, args.threshold),
            "layer1_source": "reference.npz:edge_mask",
        })
    write_csv(args.output_dir / "edge_coverage.csv", rows)
    summaries = []
    for class_name in sorted({row["class_name"] for row in rows}):
        group = [row for row in rows if row["class_name"] == class_name]
        values = [row["coverage"] for row in group if row["coverage"] != ""]
        n = sum(row["n_edge_px"] for row in group)
        covered = sum(row["n_covered_px"] for row in group)
        summaries.append({"class_name": class_name, "n_images": len(group),
                          "n_valid_images": len(values), "n_edge_px": n,
                          "n_covered_px": covered,
                          "coverage_mean": float(np.mean(values)) if values else "",
                          "coverage_pixel_weighted": covered / n if n else ""})
    write_csv(args.output_dir / "edge_coverage_summary.csv", summaries)
    audit = {"n_images": len(rows), "n_reframed": reframed,
             "edge_source": args.edge_source, "sigma": args.sigma,
             "threshold": args.threshold,
             "coverage_mean": float(np.mean([r["coverage"] for r in rows if r["coverage"] != ""])),
             "note": "Continuous black-on-white TEED inverted, bilinear upsampled, then saved reframe applied; thresholded without additional thinning (Task 0-b)."}
    (args.output_dir / "edge_coverage_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    for row in summaries:
        print(f"{row['class_name']}: {row['coverage_mean']:.4f}")


if __name__ == "__main__":
    main()
