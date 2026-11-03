"""Scores of SwiftSketch sketches with the tools of the main table (F4 / P4 / R4 of
tools/measure_edge_prf.py against TEED edges, Recognition of the element evaluator's CLIP
classifier (tools/swiftsketch_recognition.py), DreamSim and MS-SSIM of compute_xdog_perceptual_scores.py).

    refs LIST DATA_ROOT REFS      per image of LIST the reference: the npz image masked with
                                  its mask as SwiftSketch's input (utils.create_masked_image,
                                  512 px; REFS/<class>/<sample>.png), and its TEED edges
                                  (generate_teed_inputs.py with its defaults, REFS/teed/), GPU
    score GEN LIST REFS --tags    for each tag (n16_s0, ...) the sketches GEN/<class>/<sample>/
                                  <tag>.png: eval inputs, edge PRF, Recognition, perceptual
                                  (GPU), then GEN/scores/summary.json (means per tag)

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_eval.py refs|score ...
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
TEED_REPO = Path.home() / "sketch/TEED"


def rows_of(list_file):
    return [line.split() for line in Path(list_file).read_text().splitlines() if line.strip()]


def refs(opts):
    data_root, out, list_file = Path(opts.data_root).resolve(), Path(opts.refs).resolve(), Path(opts.list).resolve()
    sys.path.insert(0, str(ROOT / "SwiftSketch"))
    import utils.sketch_utils as sketch_utils

    teed_rows = []
    for cls, name in rows_of(list_file):
        stem = Path(name).stem
        path = out / cls / f"{stem}.png"
        if not path.exists():
            entry = sketch_utils.load_entry(str(data_root / cls / name))
            path.parent.mkdir(parents=True, exist_ok=True)
            sketch_utils.create_masked_image(entry["image"], entry["mask"]).save(path)
        teed_rows.append({"reference_image": str(path.resolve()), "class_name": cls,
                          "sample_id": stem[len(cls) + 1:]})
    csv_path = out / "teed_input.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(teed_rows[0]))
        w.writeheader()
        w.writerows(teed_rows)
    if all((out / "teed" / r["class_name"] / f"{r['class_name']}_{r['sample_id']}_teed.png").exists()
           for r in teed_rows):
        print("TEED already there")
        return 0
    subprocess.run([QPY, str(EVAL / "generate_teed_inputs.py"), "--input-csv", str(csv_path),
                    "--output-dir", str(out / "teed"), "--output-csv", str(out / "teed.csv"),
                    "--teed-repo", str(TEED_REPO), "--device", "cuda"], check=True, cwd=EVAL)
    return 0


def score(opts):
    gen, refs_dir = Path(opts.gen).resolve(), Path(opts.refs).resolve()
    out = gen / "scores"
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_of(opts.list)
    env = dict(os.environ)
    summary = {}
    for tag in opts.tags:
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
                            "--teed", str(refs_dir / "teed"), "--output", str(prf)], check=True, cwd=ROOT)
        rec = out / f"{tag}_scores.csv"
        if not rec.exists():
            (out / "logs").mkdir(exist_ok=True)
            with (out / "logs" / f"{tag}_recognition.log").open("a") as log:
                subprocess.run([QPY, str(ROOT / "tools/swiftsketch_recognition.py"), str(inputs), str(rec)],
                               check=True, cwd=ROOT, env=env, stdout=log, stderr=log)
        per = out / f"{tag}_perceptual.json"
        if not per.exists():
            subprocess.run([QPY, str(EVAL / "compute_xdog_perceptual_scores.py"), "--input-csv", str(inputs),
                            "--output", str(per), "--device", "cuda"], check=True, cwd=EVAL, env=env)
        edge = [r for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0]
        recog = list(csv.DictReader(rec.open()))
        perceptual = json.loads(per.read_text())["results"]
        summary[tag] = {
            "images": len(rows), "F4": st.mean(float(r["f_score"]) for r in edge),
            "P4": st.mean(float(r["precision"]) for r in edge), "R4": st.mean(float(r["recall"]) for r in edge),
            "Recognition": st.mean(float(r["recognition_score"]) for r in recog),
            "DreamSim": st.mean(float(r["dreamsim_distance"]) for r in perceptual),
            "MS-SSIM": st.mean(float(r["ms_ssim"]) for r in perceptual),
            "edge_images": len(edge), "recognition_images": len(recog), "perceptual_images": len(perceptual)}
        print(tag, json.dumps(summary[tag]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs")
    r.add_argument("list")
    r.add_argument("data_root")
    r.add_argument("refs")
    s = sub.add_parser("score")
    s.add_argument("gen")
    s.add_argument("list")
    s.add_argument("refs")
    s.add_argument("--tags", nargs="+", default=["n16_s0", "n24_s0", "n32_s0"])
    opts = parser.parse_args()
    return refs(opts) if opts.cmd == "refs" else score(opts)


if __name__ == "__main__":
    sys.exit(main())
