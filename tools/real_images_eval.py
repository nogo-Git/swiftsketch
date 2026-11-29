"""Scores of the real-photo sketches (outputs/real_images/plan.md §4) with the evaluation code of the main table.

    score SEED     GPU job: for V2 / KM (n 16 / 24 / 32) and SwiftSketch (iii) 500 / F1:
                   eval inputs (tools/build_stage1_eval_inputs.py: reference = the run's input.png, the masked input;
                   SwiftSketch uses the same reference, the KM_n16 input.png of the image), TEED of the references
                   (~/sketch/eval/generate_teed_inputs.py, as tools/swiftsketch_eval.py refs), F4 / P4 / R4
                   (tools/measure_edge_prf.py, sigma 4), Recognition (tools/swiftsketch_recognition.py: the
                   CLIPRecognitionScorer of the element evaluator), DreamSim / MS-SSIM
                   (~/sketch/eval/compute_xdog_perceptual_scores.py) -> outputs/real_images/eval/
    summary SEED   CPU: R_out / R_elem as tools/summarize_main_v2.py (outline = boundary of the npz mask, element
                   contours = the SAM 3 masks of the image's V2_n16 run mapped back with to_original, 4 px), the
                   SAM 3 element counts, per image tables -> eval/per_image_s<seed>.csv

Usage (from the repo root): python tools/real_images_eval.py score 0
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/real_images"
EV = OUT / "eval"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
EVAL = Path.home() / "sketch/eval"
TEED_REPO = Path.home() / "sketch/TEED"
NS = (16, 24, 32)
STOP = REPO / "outputs/auto_improve/jobs/stop" / os.environ.get("AI_JOB", "none")
FIELDS = ["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"]


def tags(seed):
    return [f"{m}_n{n}_s{seed}" for m in ("V2", "KM") for n in NS] + \
           [f"SW{m}_n{n}_s{seed}" for m in ("iii500", "F1") for n in NS]


def references():
    """{sample: (class, input.png of its KM_n16_s0 run)}"""
    refs = {}
    for meta in sorted((OUT / "runs/KM_n16_s0").glob("*/*/*/meta.json")):
        m = json.loads(meta.read_text())
        refs[m["image_id"]] = (m["class"], meta.parent / "input.png")
    return refs


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def run(cmd, cwd=REPO):
    print("RUN", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def score(seed):
    inputs = EV / "inputs"
    refs = references()
    run([PY, "tools/build_stage1_eval_inputs.py", "--runs", OUT / "runs", "--output-dir", inputs, "--conditions",
         *[t for t in tags(seed) if not t.startswith("SW")]])
    for m in ("iii500", "F1"):
        for n in NS:
            rows = []
            for sample, (cls, ref) in sorted(refs.items()):
                sk = OUT / "swiftsketch" / m / f"s{seed}" / cls / sample / f"n{n}_s{seed}_w5.png"
                if sk.exists():
                    rows.append({"reference_image": str(ref), "sketch_image": str(sk), "class_name": cls,
                                 "stroke_count": n, "sample_id": sample})
            write_csv(inputs / f"SW{m}_n{n}_s{seed}.csv", rows)
    teed_csv = EV / "teed_input.csv"
    with teed_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["reference_image", "class_name", "sample_id"])
        w.writeheader()
        for sample, (cls, ref) in sorted(refs.items()):
            w.writerow({"reference_image": str(ref), "class_name": cls, "sample_id": sample[len(cls) + 1:]})
    if not all((EV / "teed" / cls / f"{s}_teed.png").exists() for s, (cls, _) in refs.items()):
        run([QPY, EVAL / "generate_teed_inputs.py", "--input-csv", teed_csv, "--output-dir", EV / "teed",
             "--output-csv", EV / "teed.csv", "--teed-repo", TEED_REPO, "--device", "cuda"], cwd=EVAL)
    for tag in tags(seed):
        if STOP.exists():
            return 3
        csv_path = inputs / f"{tag}.csv"
        prf = EV / f"{tag}_edge_prf.csv"
        if not prf.exists():
            run([PY, "tools/measure_edge_prf.py", "--inputs", inputs, "--conditions", tag, "--teed", EV / "teed",
                 "--output", prf])
        rec = EV / f"{tag}_recognition.csv"
        if not rec.exists():
            run([QPY, "tools/swiftsketch_recognition.py", csv_path, rec])
        per = EV / f"{tag}_perceptual.json"
        if not per.exists():
            run([QPY, EVAL / "compute_xdog_perceptual_scores.py", "--input-csv", csv_path, "--output", per,
                 "--device", "cuda"], cwd=EVAL)
    return 0


METRICS = ("F4", "P4", "R4", "Recognition", "DreamSim", "MS-SSIM", "R_out", "R_elem", "ink")
TRAIN_CLASSES = ("bird", "cat", "dog", "elephant")      # SwiftSketch's training classes among the 7 (comments.md 1)


def summary(seed):
    import statistics as st

    import numpy as np
    from scipy.ndimage import distance_transform_edt

    import summarize_main_v2 as smv
    from measure_edge_prf import INK_THRESHOLD, load_ink

    smv.BASE, smv.SAMPLES = OUT, OUT / "data"
    reference = smv.Reference()
    images = {r["key"]: r for r in csv.DictReader((OUT / "images.csv").open()) if r["status"] == "ok"}
    rows = []
    for tag in tags(seed):
        method, n = tag.rsplit("_", 2)[0], int(tag.rsplit("_", 2)[1][1:])
        prf = {r["sample_id"]: r for r in csv.DictReader((EV / f"{tag}_edge_prf.csv").open())
               if float(r["sigma"]) == 4.0 and r["condition"] == tag}
        rec = {r["sample_id"]: float(r["recognition_score"]) for r in csv.DictReader((EV / f"{tag}_recognition.csv").open())}
        per = {r["sample_id"]: r for r in json.loads((EV / f"{tag}_perceptual.json").read_text())["results"]}
        for r in csv.DictReader((EV / "inputs" / f"{tag}.csv").open()):
            sample, cls = r["sample_id"], r["class_name"]
            outline, contours = reference(cls, sample)
            ink = load_ink(Path(r["sketch_image"]), INK_THRESHOLD, True)
            near = distance_transform_edt(~ink) <= smv.SIGMA
            meta = json.loads(next((OUT / "runs/V2_n16_s0" / cls / sample).glob("*/meta.json")).read_text())
            rows.append({
                "method": method, "n": n, "seed": seed, "class": cls, "image": sample,
                "group": "train" if cls in TRAIN_CLASSES else "eval_only",
                "mask_iou_coco": float(images[sample]["iou_rmbg_coco"]),
                "F4": float(prf[sample]["f_score"]), "P4": float(prf[sample]["precision"]),
                "R4": float(prf[sample]["recall"]), "Recognition": rec[sample],
                "DreamSim": per[sample]["dreamsim_distance"], "MS-SSIM": per[sample]["ms_ssim"],
                "R_out": float((outline & near).sum() / outline.sum()),
                "R_elem": (st.mean(float((c & near).sum() / c.sum()) for c in contours.values())
                           if contours else float("nan")),
                "ink": int(ink.sum()),
                "K": len([p for p in meta["effective_parts"] if p["name"] != "outline"]),
                "sam_dropped": ";".join(meta.get("sam_dropped_parts", [])),
            })
    path = EV / f"per_image_s{seed}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows ->", path)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "tools"))
    sys.exit({"score": score, "summary": summary}[sys.argv[1]](int(sys.argv[2])))
