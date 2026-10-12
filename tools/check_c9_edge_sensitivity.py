"""Sensitivity of the table-1 edge P/R/F to the tolerance sigma and the TEED threshold.

Table 1 (tools/compare_kmeans_d0b_v2.py) reports P4/R4/F4: sigma = 4 px, TEED
threshold 0.25. This script re-measures the same 900 sketches (ControlSketch v2
K-Means and D0b v2, n = 16/24/32, seeds 0-2, 50 images) with the functions of
tools/measure_edge_prf.py, from the saved final_sketch.png and
~/sketch/eval/teed_images/*_teed.png, for

    sigma in {2, 4, 8} px at threshold 0.25      (P, R, F)
    threshold in {0.15, 0.25, 0.35} at sigma 4   (P, R, F)

and checks the threshold-0.25 values against the existing edge-P/R/F CSVs.
Aggregation is that of table 1: per seed the mean over 50 images, then mean
and sample SD (ddof = 1) over the 3 seeds; the difference D0b v2 - ControlSketch
is the mean of the 3 per-seed differences, with se50 (each image averaged over
seeds, then SE over the 50 images). It runs no generation and writes only under
outputs/analysis/check_c9/:

    per_image.csv     one row per (method, n, seed, image, threshold, sigma)
    summary.csv       one row per (n, threshold, sigma, metric)
    summary.txt       the tables and whether the ordering matches sigma 4 / 0.25
"""

import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from measure_edge_prf import (  # noqa: E402
    DEFAULT_TEED, INK_THRESHOLD, load_ink, load_reference, prf,
)

ANALYSIS = ROOT / "outputs/analysis"
OUT_DIR = ANALYSIS / "check_c9"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
METHODS = ("ControlSketch", "D0b v2")
SETTINGS = [(0.25, 2.0), (0.25, 4.0), (0.25, 8.0), (0.15, 4.0), (0.35, 4.0)]
BASELINE = (0.25, 4.0)
METRICS = (("P", "precision"), ("R", "recall"), ("F", "f_score"))


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sources(method, n, seed):
    """(scores CSV, edge-P/R/F CSV, tag), as in compare_kmeans_d0b_v2.py."""
    if method == "ControlSketch":
        tag, prefix = f"KM_n{n}_s{seed}", "v2_kmeans_p4"
    else:
        tag, prefix = f"D0b_n{n}_s{seed}", "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
    return ANALYSIS / f"{prefix}_eval/{tag}_scores.csv", ANALYSIS / f"{prefix}_edge_prf.csv", tag


def measure_all():
    """per_image rows and the largest deviation from the existing CSVs at threshold 0.25."""
    rows, max_dev, checked = [], 0.0, 0
    for method in METHODS:
        for n in NS:
            for seed in SEEDS:
                scores, prf_csv, tag = sources(method, n, seed)
                existing = {(r["sample_id"], float(r["sigma"])): r for r in rows_of(prf_csv)
                            if r["condition"] == tag}
                entries = rows_of(scores)
                if len(entries) != 50:
                    raise SystemExit(f"{tag}: {len(entries)} images")
                for entry in entries:
                    sketch = load_ink(entry["sketch_image"], INK_THRESHOLD, True)
                    references = {t: load_reference(DEFAULT_TEED, entry["class_name"],
                                                    entry["sample_id"], sketch.shape, t)
                                  for t in {t for t, _ in SETTINGS}}
                    for threshold, sigma in SETTINGS:
                        measured = prf(sketch, references[threshold], sigma)
                        if measured is None:
                            raise SystemExit(f"{tag} {entry['sample_id']}: empty sketch or reference")
                        if threshold == 0.25:
                            old = existing[(entry["sample_id"], sigma)]
                            max_dev = max(max_dev, *(abs(float(old[k]) - measured[k])
                                                     for _, k in METRICS))
                            checked += 1
                        rows.append({"method": method, "n": n, "seed": seed,
                                     "class_name": entry["class_name"],
                                     "sample_id": entry["sample_id"],
                                     "threshold": threshold, "sigma": sigma, **measured,
                                     "sketch_image": entry["sketch_image"]})
                print(f"measured {tag}", flush=True)
    return rows, max_dev, checked


def matching_demo():
    """One sketch pixel next to a 9-pixel reference segment: no one-to-one matching."""
    reference = np.zeros((21, 21), dtype=bool)
    reference[10, 6:15] = True
    sketch = np.zeros_like(reference)
    sketch[10, 10] = True
    return prf(sketch, reference, 4.0)


def summarize(rows):
    index = {}
    for r in rows:
        index.setdefault((r["n"], r["threshold"], r["sigma"], r["method"], r["seed"]), {})[
            r["sample_id"]] = r
    out = []
    for n in NS:
        for threshold, sigma in SETTINGS:
            for label, key in METRICS:
                runs = {(m, s): index[(n, threshold, sigma, m, s)] for m in METHODS for s in SEEDS}
                images = sorted(set.intersection(*(set(v) for v in runs.values())))
                per_seed = {m: [st.mean(runs[(m, s)][k][key] for k in images) for s in SEEDS]
                            for m in METHODS}
                seed_diffs = [b - a for a, b in zip(per_seed["ControlSketch"], per_seed["D0b v2"])]
                image_diffs = [st.mean(runs[("D0b v2", s)][k][key] - runs[("ControlSketch", s)][k][key]
                                       for s in SEEDS) for k in images]
                out.append({
                    "n": n, "threshold": threshold, "sigma": sigma, "metric": label,
                    "images": len(images),
                    "cs_mean": st.mean(per_seed["ControlSketch"]),
                    "cs_sd": st.stdev(per_seed["ControlSketch"]),
                    "d0b_mean": st.mean(per_seed["D0b v2"]),
                    "d0b_sd": st.stdev(per_seed["D0b v2"]),
                    "diff_mean": st.mean(seed_diffs),
                    "diff_se50": st.stdev(image_diffs) / len(image_diffs) ** 0.5,
                    "diff_per_seed": " ".join(f"{d:+.4f}" for d in seed_diffs),
                    "seeds_d0b_higher": sum(d > 0 for d in seed_diffs),
                    "images_d0b_higher": sum(d > 0 for d in image_diffs),
                })
    base = {(r["n"], r["metric"]): r["diff_mean"] > 0 for r in out
            if (r["threshold"], r["sigma"]) == BASELINE}
    for r in out:
        r["same_order_as_baseline"] = (r["diff_mean"] > 0) == base[(r["n"], r["metric"])]
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, max_dev, checked = measure_all()
    summary = summarize(rows)
    demo = matching_demo()

    lines = [f"runs: {len(rows) // len(SETTINGS)} sketches; threshold 0.25 vs existing edge-P/R/F CSVs: "
             f"{checked} (image, sigma) pairs, max |difference| {max_dev:.3g}",
             "aggregation: per-seed mean over 50 images, then mean ± SD (ddof = 1) over seeds 0-2;",
             "Δ = D0b v2 − ControlSketch, mean of the 3 per-seed differences ± se50;",
             "seeds↑ / images↑: seeds (of 3) and seed-averaged images (of 50) where D0b v2 is higher",
             f"matching demo (1 sketch px beside a 9 px reference segment, sigma 4): "
             f"P = {demo['precision']:.3f}, R = {demo['recall']:.3f} -- every reference pixel "
             f"within 4 px of the one sketch pixel counts as recalled",
             ""]
    for threshold, sigma in SETTINGS:
        tag = " (table 1)" if (threshold, sigma) == BASELINE else ""
        lines.append(f"## TEED threshold {threshold}, sigma {sigma:g} px{tag}")
        lines.append(f"{'n':>3s} {'':2s} {'ControlSketch':>14s} {'D0b v2':>14s} {'Δ ± se50':>17s}"
                     f" {'Δ per seed':>24s} {'seeds↑':>6s} {'images↑':>8s} {'order':>6s}")
        for r in summary:
            if (r["threshold"], r["sigma"]) != (threshold, sigma):
                continue
            lines.append(f"{r['n']:>3d} {r['metric']:2s} {r['cs_mean']:.4f}±{r['cs_sd']:.4f}"
                         f" {r['d0b_mean']:.4f}±{r['d0b_sd']:.4f}"
                         f" {r['diff_mean']:+.4f}±{r['diff_se50']:.4f} {r['diff_per_seed']:>24s}"
                         f" {r['seeds_d0b_higher']:>4d}/3 {r['images_d0b_higher']:>5d}/50"
                         f" {'same' if r['same_order_as_baseline'] else 'FLIP':>6s}")
        lines.append("")
    flips = [r for r in summary if not r["same_order_as_baseline"]]
    lines.append(f"orderings that differ from sigma 4 / threshold 0.25: {len(flips)}")
    for r in flips:
        lines.append(f"  n={r['n']} {r['metric']} threshold {r['threshold']} sigma {r['sigma']:g}:"
                     f" Δ {r['diff_mean']:+.4f}")

    for name, data in (("per_image.csv", rows), ("summary.csv", summary)):
        with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
