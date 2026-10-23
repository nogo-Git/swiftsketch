"""DreamSIM and MS-SSIM for every beta x n condition that has run but lacks them.

Calls ~/sketch/eval/compute_xdog_perceptual_scores.py (the script behind the
earlier *_dreamsim.json files) in the evaluator environment, one condition at a
time, writing outputs/analysis/beta_grid_perceptual/<tag>.json. The input pairs
are the evaluation inputs of each condition; for the composite seed-0 D0b set
they are taken from its scores CSV, which lists the run actually used per image.

Usage: python tools/run_beta_grid_perceptual.py [--gpu 0]
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze_beta_grid as grid  # noqa: E402

SCRIPT = Path.home() / "sketch/eval/compute_xdog_perceptual_scores.py"
PYTHON = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
FIELDS = ["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"]


def input_csv(prefix, tag):
    path = grid.ANALYSIS / f"{prefix}_eval_inputs/{tag}.csv"
    if path.is_file():
        return path
    scores = grid.ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    if not scores.is_file():
        return None
    out = grid.PERCEPTUAL / "inputs" / f"{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with scores.open(newline="", encoding="utf-8") as src, \
            out.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=FIELDS)
        writer.writeheader()
        for row in csv.DictReader(src):
            writer.writerow({k: row[k] for k in FIELDS})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args(argv)
    grid.PERCEPTUAL.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
    for (n, label), (prefix, tag) in grid.CONDITIONS.items():
        output = grid.perceptual_path(n, label)
        if output.is_file():
            continue
        source = input_csv(prefix, tag)
        if source is None:
            print(f"skip {tag}: not evaluated yet", flush=True)
            continue
        print(f"run  {tag}", flush=True)
        subprocess.run([PYTHON, str(SCRIPT), "--input-csv", str(source),
                        "--output", str(output), "--device", "cuda"],
                       check=True, env=env, cwd=str(SCRIPT.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
