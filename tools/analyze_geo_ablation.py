"""Geometry-loss ablation (v2 phases 8, 9, 11) next to D0b v2 and the baselines.

Seed 0, the 50 evaluation images, n = 16 / 24 / 32. Conditions:
    CS       ControlSketch: K-Means init, no geometry loss (v2 phase 4)
    CS+geo   K-Means init + geometry loss on the element reference (v2 phase 2)
    D0b      the proposed method, D0b v2 (the composite seed-0 set v2_d0b_s0)
    A        D0b without SDS: geometry loss alone        (NoSDS, phases 8 / 9)
    B        D0b, position term only (w_cov = 0)          (PosOnly, phases 8 / 11)
    C        D0b, coverage term only (w_pos = 0)          (CovOnly, phases 8 / 11)

Reads the evaluator CSVs (Coverage, Recognition), the edge P/R/F CSVs (P4, R4,
F4 and skel_px, the skeleton pixel count that is the denominator of P4) and the
DreamSIM / MS-SSIM JSONs; sil_cov (share of the foreground boundary within 4 px
of the sketch) is measured as in tools/analyze_beta_grid.py. Every difference
is paired with D0b over the same images: mean +- standard error.

With --run-perceptual the missing DreamSIM / MS-SSIM JSONs of A / B / C are
computed first, in the evaluator environment on --gpu.

Each A / B / C run is tagged with the host and GPU model that ran it (worker
logs are named by GPU UUID; output_v2_logs/gpu_hosts.tsv maps it to the host), and the summary repeats the paired differences per GPU model, so a
difference between GPUs in the metrics, not only in time, would show.

Writes outputs/analysis/geo_ablation/{summary.txt, per_image.csv, timing.txt}.
"""

import argparse
import csv
import json
import os
import re
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import analyze_beta_grid as grid  # noqa: E402

ANALYSIS = ROOT / "outputs/analysis"
OUT_DIR = ANALYSIS / "geo_ablation"
PERCEPTUAL = OUT_DIR / "perceptual"
LOGS = ROOT / "ControlSketch/output_v2_logs"
SCRIPT = Path.home() / "sketch/eval/compute_xdog_perceptual_scores.py"
PYTHON = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
NS = (16, 24, 32)
LABELS = ("CS", "CS+geo", "D0b", "A", "B", "C")
ABLATION = {"A": ("NoSDS", {16: 8, 24: 9, 32: 9}),
            "B": ("PosOnly", {16: 8, 24: 11, 32: 11}),
            "C": ("CovOnly", {16: 8, 24: 11, 32: 11})}
METRICS = ("F4", "P4", "R4", "Coverage", "Recognition", "DreamSIM", "MS-SSIM",
           "skel_px", "sil_cov")


def condition(n, label):
    """(eval prefix, tag, perceptual JSON) of one cell."""
    if label == "CS":
        tag = f"KM_n{n}_s0"
        return "v2_kmeans_p4", tag, ANALYSIS / f"beta_grid_perceptual/{tag}.json"
    if label == "CS+geo":
        tag = f"KMgeo_n{n}_s0"
        return "v2_kmgeo_p2", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if label == "D0b":
        tag = f"D0b_n{n}_s0"
        return "v2_d0b_s0", tag, ANALYSIS / f"beta_grid_perceptual/{tag}.json"
    name, phases = ABLATION[label]
    tag = f"{name}_n{n}_s0"
    return f"v2_ablate_p{phases[n]}", tag, PERCEPTUAL / f"{tag}.json"


def run_perceptual(gpu):
    PERCEPTUAL.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    for n in NS:
        for label in ABLATION:
            prefix, tag, output = condition(n, label)
            source = ANALYSIS / f"{prefix}_eval_inputs/{tag}.csv"
            if output.is_file() or not source.is_file():
                continue
            print(f"perceptual {tag}", flush=True)
            subprocess.run([PYTHON, str(SCRIPT), "--input-csv", str(source),
                            "--output", str(output), "--device", "cuda"],
                           check=True, env=env, cwd=str(SCRIPT.parent))


def load(n, label, cache):
    """{sample_id: {metric: value}}; None until the cell has all 50 scores."""
    prefix, tag, perceptual_path = condition(n, label)
    scores_path = ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    prf_path = ANALYSIS / f"{prefix}_edge_prf.csv"
    if not scores_path.is_file() or not prf_path.is_file():
        return None
    prf = {r["sample_id"]: r for r in grid.rows_of(prf_path)
           if r["condition"] == tag and float(r["sigma"]) == grid.SIGMA}
    scores = {r["sample_id"]: r for r in grid.rows_of(scores_path)}
    if len(scores) != 50 or set(scores) != set(prf):
        return None
    perceptual = {}
    if perceptual_path.is_file():
        data = json.loads(perceptual_path.read_text(encoding="utf-8"))
        perceptual = {r["sample_id"]: r for r in data["results"]}
    out = {}
    for sample, row in scores.items():
        key = (tag, sample)
        if key not in cache:
            cache[key] = grid.geometry(row)
        if abs(cache[key]["R4"] - float(prf[sample]["recall"])) > 1e-9:
            raise SystemExit(f"silhouette ink differs from edge P/R/F for {tag} {sample}")
        p = perceptual.get(sample, {})
        out[sample] = {
            "F4": float(prf[sample]["f_score"]),
            "P4": float(prf[sample]["precision"]),
            "R4": float(prf[sample]["recall"]),
            "Coverage": float(row["coverage"]),
            "Recognition": float(row["recognition_score"]),
            "DreamSIM": p.get("dreamsim_distance"),
            "MS-SSIM": p.get("ms_ssim"),
            "skel_px": float(prf[sample]["n_sketch_px"]),
            "sil_cov": cache[key]["sil_cov"],
            "sketch": row["sketch_image"],
        }
    return out


def fmt(metric, value):
    if value is None:
        return "—"
    return f"{value:.0f}" if metric == "skel_px" else f"{value:.3f}"


def fmt_diff(metric, diff):
    if diff is None:
        return "—"
    if metric == "skel_px":
        return f"{diff[0]:+.0f}±{diff[1]:.0f}"
    return f"{diff[0]:+.3f}±{diff[1]:.3f}"


def gpu_names():
    """{UUID: (host, model)}: output_v2_logs/gpu_hosts.tsv, else the local nvidia-smi."""
    table = LOGS / "gpu_hosts.tsv"
    if table.is_file():
        with table.open(newline="", encoding="utf-8") as stream:
            return {r["uuid"]: (r["host"], r["model"].replace("NVIDIA ", ""))
                    for r in csv.DictReader(stream, delimiter="\t")}
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        host = os.uname().nodename
        return {m.group(2): (host, m.group(1).replace("NVIDIA ", "")) for m in
                re.finditer(r"GPU \d+: (.+?) \(UUID: (GPU-[0-9a-f-]+)\)", listing)}
    except OSError:
        return {}


def finished_runs():
    """[(tag, sample_id, host, GPU model, seconds)] from the DONE lines of the worker logs."""
    names = gpu_names()
    runs = []
    # phase*_gpu<UUID>.log: the npalgpu01 chain; dist_<host>_gpu<UUID>[.v1].log: run_v2_dist.sh workers.
    for log in sorted([*LOGS.glob("phase*_gpu*.log"), *LOGS.glob("dist_*_gpu*.log")]):
        gpu = log.name.split("_gpu", 1)[1].split(".")[0]
        host, model = names.get(gpu, ("?", gpu))
        for match in re.finditer(r"^DONE  (\S+) \S+/(\S+) (\d+)s$",
                                 log.read_text(errors="replace"), re.M):
            runs.append((match.group(1), match.group(2), host, model, int(match.group(3))))
    return runs


def timing(runs):
    """Seconds per run by tag, host and GPU model."""
    seconds = defaultdict(list)
    for tag, _, host, model, value in runs:
        seconds[(tag, f"{host} {model}")].append(value)
    lines = [f"{'tag':22s} {'GPU':22s} {'runs':>5s} {'mean s':>8s} {'median s':>9s}"]
    for (tag, gpu), values in sorted(seconds.items()):
        lines.append(f"{tag:22s} {gpu:22s} {len(values):5d} {st.mean(values):8.0f}"
                     f" {st.median(values):9.0f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-perceptual", action="store_true")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args(argv)
    if args.run_perceptual:
        run_perceptual(args.gpu)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "geometry_cache.json"
    cache = {}
    if cache_path.is_file():
        cache = {tuple(k.split("|")): v for k, v in
                 json.loads(cache_path.read_text(encoding="utf-8")).items()}

    runs = finished_runs()
    run_gpu = {(tag, sample): model for tag, sample, _, model, _ in runs}
    run_host = {(tag, sample): host for tag, sample, host, _, _ in runs}
    rows, lines, by_gpu = [], [], []
    for n in NS:
        base = load(n, "D0b", cache)
        lines.append(f"\n## n = {n}   (mean over 50 images; Δ = paired difference vs D0b, mean ± se)")
        lines.append(f"{'':8s} " + " ".join(f"{m:>12s}" for m in METRICS))
        for label in LABELS:
            data = load(n, label, cache)
            if data is None:
                lines.append(f"{label:8s} -- not evaluated yet")
                continue
            lines.append(f"{label:8s} " + " ".join(
                f"{fmt(m, grid.mean_of(data, m)):>12s}" for m in METRICS))
            if label != "D0b" and base is not None:
                lines.append(f"{'  Δ':8s} " + " ".join(
                    f"{fmt_diff(m, grid.paired(data, base, m)):>12s}" for m in METRICS))
            tag = condition(n, label)[1]
            for sample, values in sorted(data.items()):
                rows.append({"n": n, "condition": label, "image": sample,
                             "host": run_host.get((tag, sample), ""),
                             "gpu": run_gpu.get((tag, sample), ""), **values})
            if label in ABLATION and base is not None:
                for gpu in sorted({run_gpu.get((tag, s), "?") for s in data}):
                    part = {s: v for s, v in data.items() if run_gpu.get((tag, s), "?") == gpu}
                    by_gpu.append(f"n={n:2d} {label} {gpu:12s} {len(part):3d} " + " ".join(
                        f"{fmt_diff(m, grid.paired(part, base, m)):>12s}" for m in METRICS))
    if rows:
        with (OUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    cache_path.write_text(json.dumps({"|".join(k): v for k, v in cache.items()}),
                          encoding="utf-8")
    if by_gpu:
        lines.append("\n## paired Δ vs D0b by the GPU that ran the ablation run (images differ between rows)")
        lines.append(f"{'':24s} {'img':>3s} " + " ".join(f"{m:>12s}" for m in METRICS))
        lines.extend(by_gpu)
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / "timing.txt").write_text(timing(runs) + "\n", encoding="utf-8")
    print(text)
    print("\n## seconds per run\n" + timing(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
