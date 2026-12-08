#!/usr/bin/env python3
"""The scores of tools/swiftsketch_eval.py score, computed on the CPU (the user's request of 12/8: the GPUs
were all taken by other users; score on the CPU instead of waiting).

Same steps, scripts, models and references as tools/swiftsketch_eval.py score (unchanged, not imported):
  F4 / P4 / R4   tools/measure_edge_prf.py (CPU anyway)
  Recognition    CLIPRecognitionScorer of the element evaluator (openai/clip-vit-large-patch14, its default
                 prompts, the CommonSketch classes), as tools/swiftsketch_recognition.py but device="cpu"
                 (Top-1 / Top-3 from target_rank)
  DreamSim, MS-SSIM   ~/sketch/eval/compute_xdog_perceptual_scores.py --device cpu
The same output files (GEN/scores/<tag>_edge_prf.csv, _scores.csv, _perceptual.json, summary.json); a file that
is there is not computed again. Threads: --threads (OMP / MKL / torch), run under nice by the caller.

    score GEN LIST REFS --tags n16_s0_w5 ... [--threads 4]
    recog INPUT_CSV OUTPUT_CSV            (internal; the Qwen env python)
"""

import argparse
import csv
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
EVAL = Path.home() / "sketch/eval"
EVALUATOR = EVAL / "element_evaluator"


def rows_of(list_file):
    return [line.split() for line in Path(list_file).read_text().splitlines() if line.strip()]


def recog(inp, outp):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    sys.path.insert(0, str(EVALUATOR))
    from scripts.evaluate import DEFAULT_COMMONSENSE_JSON
    from src.commonsense import load_element_database
    from src.recognition import CLIPRecognitionScorer

    scorer = CLIPRecognitionScorer(list(load_element_database(str(DEFAULT_COMMONSENSE_JSON))), device="cpu")
    out = []
    for r in csv.DictReader(open(inp, newline="")):
        d = scorer.score_details(r["sketch_image"], r["class_name"])
        out.append({"sample_id": r["sample_id"], "class_name": r["class_name"], "stroke_count": r["stroke_count"],
                    "sketch_image": r["sketch_image"], "recognition_score": d["target_probability"],
                    "target_rank": d["target_rank"]})
    tmp = Path(str(outp) + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    tmp.rename(outp)


def score(gen, list_file, refs_dir, tags, threads=4):
    gen, refs_dir = Path(gen).resolve(), Path(refs_dir).resolve()
    out = gen / "scores"
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_of(list_file)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    summary = {}
    for tag in tags:
        n = int(tag.split("_")[0][1:])
        inputs = out / f"{tag}.csv"
        with inputs.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
            for cls, name in rows:
                stem = Path(name).stem
                w.writerow([refs_dir / cls / f"{stem}.png", gen / cls / stem / f"{tag}.png", cls, n, stem])
        prf = out / f"{tag}_edge_prf.csv"
        if not prf.exists():
            subprocess.run([PY, str(ROOT / "tools/measure_edge_prf.py"), "--inputs", str(out), "--conditions", tag,
                            "--teed", str(refs_dir / "teed"), "--output", str(prf)], check=True, cwd=ROOT, env=env)
        rec = out / f"{tag}_scores.csv"
        if not rec.exists():
            (out / "logs").mkdir(exist_ok=True)
            with (out / "logs" / f"{tag}_recognition.log").open("a") as log:
                subprocess.run([QPY, str(Path(__file__).resolve()), "recog", str(inputs), str(rec)],
                               check=True, cwd=ROOT, env=env, stdout=log, stderr=log)
        per = out / f"{tag}_perceptual.json"
        if not per.exists():
            subprocess.run([QPY, str(EVAL / "compute_xdog_perceptual_scores.py"), "--input-csv", str(inputs),
                            "--output", str(per), "--device", "cpu"], check=True, cwd=EVAL, env=env)
        edge = [r for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0]
        recog_rows = list(csv.DictReader(rec.open()))
        perceptual = json.loads(per.read_text())["results"]
        summary[tag] = {
            "images": len(rows), "F4": st.mean(float(r["f_score"]) for r in edge),
            "P4": st.mean(float(r["precision"]) for r in edge), "R4": st.mean(float(r["recall"]) for r in edge),
            "Recognition": st.mean(float(r["recognition_score"]) for r in recog_rows),
            "DreamSim": st.mean(float(r["dreamsim_distance"]) for r in perceptual),
            "MS-SSIM": st.mean(float(r["ms_ssim"]) for r in perceptual),
            "edge_images": len(edge), "recognition_images": len(recog_rows), "perceptual_images": len(perceptual),
            "device": "cpu"}
        print(tag, json.dumps(summary[tag]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "recog":
        recog(sys.argv[2], sys.argv[3])
        return 0
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["score"])
    p.add_argument("gen")
    p.add_argument("list")
    p.add_argument("refs")
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    return score(a.gen, a.list, a.refs, a.tags, a.threads)


if __name__ == "__main__":
    sys.exit(main())
