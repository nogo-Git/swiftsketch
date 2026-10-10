"""Review conditions C2 and C3 next to the three baselines, n = 16, seed 0.

    C2         uniform weights: w_k = 1/K for the stroke allocation and the
               coverage weight (ControlSketch/object_sketching_uniform.py)
    C3         the proposed initialization only, geometry loss off
               (--geo_pos_weight 0 --geo_cov_weight 0 --geo_tan_weight 0)
    proposed   D0b v2, the composite set v2_d0b_s0 of Table 3
    CS         ControlSketch (K-Means init, no geometry loss), v2_kmeans_p4
    geo        + geometry loss (K-Means init + geometry loss), v2_kmgeo_p2

None of the baselines is rerun. Metrics as in Table 3 - F4, P4, R4 (edge P/R/F
at sigma 4), Recognition, DreamSIM, MS-SSIM - plus skel_px, the pixel count of
the thinned sketch (the denominator of P4). Per condition the mean over the 50
images; per (condition, baseline) the paired difference, mean +- standard error
(SD of the per-image differences / sqrt(50)), and the two-sided Wilcoxon
signed-rank p value of the per-image differences. Conditions not yet evaluated
are left out.

Writes outputs/review_c2c3/analysis/{summary.csv, summary.txt, per_image.csv}.

Usage: python tools/summarize_review_c2c3.py
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
OUT = ROOT / "outputs/review_c2c3/analysis"
CONDS = ("C2", "C3")
# label -> (eval prefix, tag, perceptual JSON)
BASELINES = {
    "proposed": ("v2_d0b_s0", "D0b_n16_s0", ANALYSIS / "perceptual_v2/D0b_n16_s0_dreamsim.json"),
    "CS": ("v2_kmeans_p4", "KM_n16_s0", ANALYSIS / "perceptual_v2/KM_n16_s0_dreamsim.json"),
    "geo": ("v2_kmgeo_p2", "KMgeo_n16_s0", ANALYSIS / "perceptual_v2/KMgeo_n16_s0_dreamsim.json"),
}
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSIM", "MS-SSIM", "skel_px")


def sources(cond):
    """(scores CSV, edge P/R/F CSV, perceptual JSON, tag)."""
    if cond in BASELINES:
        prefix, tag, perceptual = BASELINES[cond]
        return (ANALYSIS / f"{prefix}_eval/{tag}_scores.csv",
                ANALYSIS / f"{prefix}_edge_prf.csv", perceptual, tag)
    tag = f"{cond}_n16_s0"
    return (OUT / f"{cond}_eval/{tag}_scores.csv", OUT / f"{cond}_edge_prf.csv",
            OUT / f"perceptual/{tag}.json", tag)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load(cond):
    """{sample_id: {metric: value}}, or None if not evaluated yet."""
    scores, prf, perceptual, tag = sources(cond)
    if not (scores.is_file() and prf.is_file() and perceptual.is_file()):
        return None
    out = {r["sample_id"]: {"sketch": r["sketch_image"],
                            "Recognition": float(r["recognition_score"])}
           for r in rows_of(scores)}
    for r in rows_of(prf):
        if r["condition"] == tag and float(r["sigma"]) == 4.0:
            out[r["sample_id"]].update(F4=float(r["f_score"]), P4=float(r["precision"]),
                                       R4=float(r["recall"]), skel_px=int(r["n_sketch_px"]))
    for r in json.loads(perceptual.read_text(encoding="utf-8"))["results"]:
        item = out[r["sample_id"]]
        if r["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {r['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def paired(data, base, metric):
    """Mean and standard error of the per-image differences, Wilcoxon p."""
    diffs = [data[s][metric] - base[s][metric] for s in data]
    p = wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5, p


def fmt(metric, value):
    return f"{value:.0f}" if metric == "skel_px" else f"{value:.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {c: load(c) for c in (*BASELINES, *CONDS)}
    for label in BASELINES:
        if data[label] is None:
            raise SystemExit(f"baseline {label} is missing")
    lines = ["n = 16, seed 0, 50 images: mean per condition",
             f"{'cond':>9s} " + " ".join(f"{m:>11s}" for m in METRICS)]
    summary, per_image = [], []
    for cond, values in data.items():
        if values is None:
            lines.append(f"{cond:>9s}  -- not evaluated yet")
            continue
        means = {m: st.mean(v[m] for v in values.values()) for m in METRICS}
        lines.append(f"{cond:>9s} " + " ".join(f"{fmt(m, means[m]):>11s}" for m in METRICS))
        summary.append({"cond": cond, "baseline": "", **{m: round(means[m], 4) for m in METRICS}})
        for sample, v in values.items():
            per_image.append({"cond": cond, "image": sample, "sketch": v["sketch"],
                              **{m: v[m] for m in METRICS}})
    for cond in CONDS:
        if data[cond] is None:
            continue
        for label in BASELINES:
            lines.append(f"\n{cond} - {label}: paired difference, mean ± se50 (Wilcoxon p)")
            row = {"cond": cond, "baseline": label}
            for m in METRICS:
                d, se, p = paired(data[cond], data[label], m)
                row.update({f"{m}_diff": round(d, 4), f"{m}_se50": round(se, 4),
                            f"{m}_p": f"{p:.2g}"})
                spec = "+.0f" if m == "skel_px" else "+.3f"
                lines.append(f"  {m:>11s} {d:{spec}} ± {se:{spec[1:]}}  (p = {p:.2g})")
            summary.append(row)
    fields = ["cond", "baseline", *METRICS]
    fields += [f"{m}_{k}" for m in METRICS for k in ("diff", "se50", "p")]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
