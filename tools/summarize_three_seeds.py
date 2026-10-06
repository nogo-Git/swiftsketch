"""Three-seed tables: ControlSketch / + geometry loss / D0b v2, and beta 0.35 vs 0.50 at n = 32.

Reads the evaluator CSVs (Coverage, Recognition), the edge P/R/F CSVs (F4, P4,
R4 at sigma 4) and the DreamSIM / MS-SSIM JSONs of seeds 0-2; runs nothing.

    value       mean over the 50 images per seed, then mean +- SD over the 3 seeds
    difference  each image averaged over the 3 seeds first, then the paired
                difference over the 50 images, mean +- SE

Writes outputs/analysis/three_seeds/{summary.txt, per_image.csv}.
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "outputs/analysis"
OUT_DIR = ANALYSIS / "three_seeds"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
METRICS = ("F4", "P4", "R4", "Coverage", "Recognition", "DreamSIM", "MS-SSIM")


def sources(method, n, seed):
    """(eval prefix, tag, perceptual JSON) of one run set."""
    if method == "CS":
        tag = f"KM_n{n}_s{seed}"
        return "v2_kmeans_p4", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if method == "CS+geo":
        tag = f"KMgeo_n{n}_s{seed}"
        prefix = "v2_kmgeo_p2" if seed == 0 else "v2_kmgeo_p10"
        return prefix, tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if method == "D0b":
        tag = f"D0b_n{n}_s{seed}"
        prefix = "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
        return prefix, tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if method == "beta0.35":
        tag = f"D0b_b035_n{n}_s{seed}"
        if seed == 0:
            return "v2_d0b_p6", tag, ANALYSIS / f"beta_grid_perceptual/{tag}.json"
        return "v2_d0b_p10", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if method == "VLMW":   # D0b with the unreviewed VLM weights (phase 12)
        tag = f"D0bVLMW_n{n}_s{seed}"
        return "v2_vlmw_p12", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    raise ValueError(method)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load(method, n, seed):
    """{sample_id: {metric: value}} for one seed; every image must have every metric."""
    prefix, tag, perceptual = sources(method, n, seed)
    out = {}
    for row in rows_of(ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"):
        out[row["sample_id"]] = {"sketch": row["sketch_image"],
                                 "Coverage": float(row["coverage"]),
                                 "Recognition": float(row["recognition_score"])}
    for row in rows_of(ANALYSIS / f"{prefix}_edge_prf.csv"):
        if row["condition"] == tag and float(row["sigma"]) == 4.0:
            out[row["sample_id"]].update(F4=float(row["f_score"]), P4=float(row["precision"]),
                                         R4=float(row["recall"]))
    for row in json.loads(perceptual.read_text(encoding="utf-8"))["results"]:
        item = out[row["sample_id"]]
        if row["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {row['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=row["dreamsim_distance"], **{"MS-SSIM": row["ms_ssim"]})
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def seed_summary(runs, metric):
    """mean +- SD over seeds of the per-seed 50-image means."""
    means = [st.mean(r[k][metric] for k in r) for r in runs]
    return st.mean(means), st.stdev(means)


def seed_averaged(runs):
    keys = set.intersection(*(set(r) for r in runs))
    return {k: {m: st.mean(r[k][m] for r in runs) for m in METRICS} for k in keys}


def paired(a, b, metric):
    """mean +- SE over images of a - b (both already averaged over seeds)."""
    diffs = [a[k][metric] - b[k][metric] for k in sorted(set(a) & set(b))]
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5, len(diffs)


def fmt(pair, digits=3):
    return f"{pair[0]:.{digits}f}±{pair[1]:.{digits}f}"


def fmt_diff(pair):
    return f"{pair[0]:+.3f}±{pair[1]:.3f}"


def table(lines, title, labels, runs_by_label, diffs):
    lines.append(f"\n## {title}")
    lines.append(f"{'':22s} " + " ".join(f"{m:>13s}" for m in METRICS))
    averaged = {}
    for label in labels:
        runs = runs_by_label[label]
        averaged[label] = seed_averaged(runs)
        lines.append(f"{label:22s} " + " ".join(f"{fmt(seed_summary(runs, m)):>13s}"
                                                for m in METRICS))
    for name, a, b in diffs:
        cells = [paired(averaged[a], averaged[b], m) for m in METRICS]
        lines.append(f"{name:22s} " + " ".join(f"{fmt_diff(c):>13s}" for c in cells)
                     + f"   ({cells[0][2]} images)")
    return averaged


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["Values: per-seed mean over 50 images, then mean ± SD over seeds 0-2.",
             "Differences: each image averaged over the 3 seeds, then mean ± SE over the 50 images.",
             "DreamSIM: lower is better."]
    per_image = []
    for n in NS:
        runs = {label: [load(label, n, s) for s in SEEDS] for label in ("CS", "CS+geo", "D0b")}
        averaged = table(lines, f"Table 2 (3 seeds), n = {n}", ("CS", "CS+geo", "D0b"), runs,
                         [("CS+geo − CS", "CS+geo", "CS"), ("D0b − CS+geo", "D0b", "CS+geo")])
        for label, data in averaged.items():
            per_image += [{"table": "table2", "n": n, "condition": label, "image": k, **v}
                          for k, v in sorted(data.items())]
    runs = {"beta 0.50 (D0b v2)": [load("D0b", 32, s) for s in SEEDS],
            "beta 0.35": [load("beta0.35", 32, s) for s in SEEDS]}
    averaged = table(lines, "n = 32: beta 0.35 vs 0.50 (3 seeds)", list(runs), runs,
                     [("0.35 − 0.50", "beta 0.35", "beta 0.50 (D0b v2)")])
    for label, data in averaged.items():
        per_image += [{"table": "beta_n32", "n": 32, "condition": label, "image": k, **v}
                      for k, v in sorted(data.items())]
    with (OUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
