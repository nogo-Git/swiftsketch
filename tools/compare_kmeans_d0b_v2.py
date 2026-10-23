"""ControlSketch (v2 phase 4, K-Means) against D0b v2, n=16/24/32, seeds 0-2.

Reads the evaluator CSVs, the edge-P/R/F CSVs and the DreamSIM/MS-SSIM JSONs
under outputs/analysis; the only images it opens are the sketches themselves,
to measure the amount of line. Writes:

    outputs/analysis/perceptual_v2/kmeans_vs_d0b_per_image.csv   one row per run
    outputs/analysis/perceptual_v2/kmeans_vs_d0b_summary.txt     the tables

Two standard errors are given for each paired difference:
    se150  the 150 (image, seed) differences treated as independent;
    se50   the 3 seeds of an image averaged first, then over the 50 images.
se50 is the one to report: the seeds of one image share the input, the element
set and the reference, so their differences are correlated.

Amount of line, three ways:
    skel_px  pixels of the skeletonised final_sketch.png (the S of measure_edge_prf,
             so P4 = |S near E| / skel_px);
    ink_px   pixels of final_sketch.png darker than 0.5 before thinning, i.e. what
             DreamSIM actually sees;
    length   total arc length of the paths in final_svg.svg. The SVG is in the
             optimisation frame, which is rescaled per image but identically for
             both methods, so paired differences are comparable; absolute values
             are not in the final_sketch.png frame.
"""

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats
from skimage.morphology import skeletonize
from svgpathtools import svg2paths

ANALYSIS = Path.home() / "sketch/swiftsketch/outputs/analysis"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
SIGMA = 4.0
INK_THRESHOLD = 0.5
METRICS = ("F4", "P4", "R4", "cov", "rec", "dreamsim", "ms_ssim",
           "skel_px", "ink_px", "length")


def sources(method, n, seed):
    """(scores CSV, edge-P/R/F CSV, perceptual JSON, condition tag)."""
    if method == "ControlSketch":
        tag = f"KM_n{n}_s{seed}"
        return (ANALYSIS / f"v2_kmeans_p4_eval/{tag}_scores.csv",
                ANALYSIS / "v2_kmeans_p4_edge_prf.csv", tag)
    tag = f"D0b_n{n}_s{seed}"
    prefix = "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
    return (ANALYSIS / f"{prefix}_eval/{tag}_scores.csv",
            ANALYSIS / f"{prefix}_edge_prf.csv", tag)


def line_amount(sketch_png):
    image = np.asarray(Image.open(sketch_png).convert("L"), dtype=np.float32) / 255.0
    ink = image < INK_THRESHOLD
    skel = skeletonize(ink) if ink.any() else ink
    paths, _ = svg2paths(str(Path(sketch_png).with_name("final_svg.svg")))
    length = sum(path.length() for path in paths if len(path))
    return int(skel.sum()), int(ink.sum()), float(length)


def load_run(method, n, seed):
    scores_csv, prf_csv, tag = sources(method, n, seed)
    out = {}
    with scores_csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            out[row["sample_id"]] = {
                "class_name": row["class_name"], "sketch": row["sketch_image"],
                "cov": float(row["coverage"]), "rec": float(row["recognition_score"])}
    with prf_csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] == tag and float(row["sigma"]) == SIGMA:
                out[row["sample_id"]].update(
                    F4=float(row["f_score"]), P4=float(row["precision"]),
                    R4=float(row["recall"]), prf_skel_px=int(row["n_sketch_px"]))
    perceptual = json.loads((ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json").read_text())
    for row in perceptual["results"]:
        item = out[row["sample_id"]]
        if row["xdog_image"] != item["sketch"]:
            raise ValueError(f"{tag} {row['sample_id']}: perceptual JSON is for another sketch")
        item.update(dreamsim=row["dreamsim_distance"], ms_ssim=row["ms_ssim"])
    for sample_id, item in out.items():
        item["skel_px"], item["ink_px"], item["length"] = line_amount(item["sketch"])
        if item["skel_px"] != item["prf_skel_px"]:
            raise ValueError(f"{tag} {sample_id}: skeleton differs from measure_edge_prf")
        missing = [m for m in METRICS if m not in item]
        if missing:
            raise ValueError(f"{tag} {sample_id}: missing {missing}")
    if len(out) != 50:
        raise ValueError(f"{tag}: {len(out)} images, expected 50")
    return out


def fmt(value, metric):
    return f"{value:.1f}" if metric in ("skel_px", "ink_px", "length") else f"{value:.4f}"


def summarize(data):
    lines = []
    for n in NS:
        cs = {s: data[("ControlSketch", n, s)] for s in SEEDS}
        d0b = {s: data[("D0b v2", n, s)] for s in SEEDS}
        keys = sorted(set.intersection(*(set(cs[s]) & set(d0b[s]) for s in SEEDS)))
        lines.append(f"\n## n={n}  ({len(keys)} images x {len(SEEDS)} seeds)")
        lines.append(f"{'metric':9s} {'ControlSketch mean±sd(seed)':>28s} {'D0b v2 mean±sd(seed)':>24s}"
                     f" {'Δ(D0b−CS)':>11s} {'se150':>9s} {'se50':>9s} {'D0b better /150':>16s}")
        for metric in METRICS:
            cells = []
            for runs in (cs, d0b):
                per_seed = [st.mean(runs[s][k][metric] for k in keys) for s in SEEDS]
                cells.append(f"{fmt(st.mean(per_seed), metric)}±{fmt(st.stdev(per_seed), metric)}")
            diffs = [d0b[s][k][metric] - cs[s][k][metric] for s in SEEDS for k in keys]
            per_image = [st.mean(d0b[s][k][metric] - cs[s][k][metric] for s in SEEDS) for k in keys]
            se150 = st.stdev(diffs) / len(diffs) ** 0.5
            se50 = st.stdev(per_image) / len(per_image) ** 0.5
            lower_better = metric == "dreamsim"
            better = "" if metric in ("skel_px", "ink_px", "length") else \
                str(sum((d < 0) if lower_better else (d > 0) for d in diffs))
            lines.append(f"{metric:9s} {cells[0]:>28s} {cells[1]:>24s} {fmt(st.mean(diffs), metric):>11s}"
                         f" {fmt(se150, metric):>9s} {fmt(se50, metric):>9s} {better:>16s}")
        lines.append("  correlation of ΔDreamSIM with Δline (Pearson r [p] / Spearman ρ [p]):")
        for amount in ("skel_px", "ink_px", "length"):
            for label, x, y in (
                ("50 img", [st.mean(d0b[s][k][amount] - cs[s][k][amount] for s in SEEDS) for k in keys],
                 [st.mean(d0b[s][k]["dreamsim"] - cs[s][k]["dreamsim"] for s in SEEDS) for k in keys]),
                ("150 pr", [d0b[s][k][amount] - cs[s][k][amount] for s in SEEDS for k in keys],
                 [d0b[s][k]["dreamsim"] - cs[s][k]["dreamsim"] for s in SEEDS for k in keys])):
                r, pr = stats.pearsonr(x, y)
                rho, prho = stats.spearmanr(x, y)
                lines.append(f"    Δ{amount:8s} {label}: r={r:+.3f} [{pr:.2g}]  ρ={rho:+.3f} [{prho:.2g}]")
        # How much of ΔDreamSIM is left once the difference in ink is regressed out.
        x = np.array([st.mean(d0b[s][k]["ink_px"] - cs[s][k]["ink_px"] for s in SEEDS) for k in keys])
        y = np.array([st.mean(d0b[s][k]["dreamsim"] - cs[s][k]["dreamsim"] for s in SEEDS) for k in keys])
        fit = stats.linregress(x, y)
        lines.append(f"  ΔDreamSIM = {fit.intercept:+.4f} (±{fit.intercept_stderr:.4f})"
                     f" + {fit.slope * 1000:+.4f}/1000px × Δink_px   (50 images)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ANALYSIS / "perceptual_v2")
    args = parser.parse_args()
    data = {(method, n, seed): load_run(method, n, seed)
            for method in ("ControlSketch", "D0b v2") for n in NS for seed in SEEDS}
    with (args.out_dir / "kmeans_vs_d0b_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "n", "seed", "class_name", "sample_id", *METRICS, "sketch_image"])
        for (method, n, seed), runs in data.items():
            for sample_id, item in sorted(runs.items()):
                writer.writerow([method, n, seed, item["class_name"], sample_id,
                                 *(item[m] for m in METRICS), item["sketch"]])
    text = summarize(data)
    (args.out_dir / "kmeans_vs_d0b_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
