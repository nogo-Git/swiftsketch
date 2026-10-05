"""beta x n grid: one table per n, every metric next to ControlSketch and beta 0.5.

Reads only existing outputs: the evaluator CSVs (Coverage, Recognition), the
edge P/R/F CSVs (F4), the DreamSIM / MS-SSIM JSONs, and the runs themselves
for the analysis columns. Nothing is re-optimised.

Per image and condition it measures
    elements     elements given at least one initial stroke (meta.json
                 effective_parts, or step 0 of semantic_stroke_analysis.csv for
                 the stage-1 runs written before effective_parts existed)
    sil_cov      share of the foreground boundary within 4 px of the sketch
                 skeleton (as tools/measure_silhouette_share.py)
    R4_out / R4_in  recall at 4 px over the reference edges near the outline
                 (within 4 px of the foreground boundary) and over the rest;
                 the reference and ink are those of tools/measure_edge_prf.py,
                 so the two parts recombine to its R4
then prints, per n, the mean of each metric and the paired difference (mean
+- standard error) against ControlSketch and against beta 0.5.

Usage: python tools/analyze_beta_grid.py [--output-dir DIR]
(conditions not evaluated yet are listed as such)
"""

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

import semantic_init  # noqa: E402
from measure_edge_prf import (  # noqa: E402
    DEFAULT_TEED, EDGE_THRESHOLD, INK_THRESHOLD, load_ink, load_reference,
)

ANALYSIS = ROOT / "outputs/analysis"
SAMPLES = ROOT / "SDXL_samples"
PERCEPTUAL = ANALYSIS / "beta_grid_perceptual"
SIGMA = 4.0
NS = (16, 24, 32)

# (n, label) -> (eval prefix, tag). The label is the beta, or "CS".
CONDITIONS = {}
for _n in NS:
    CONDITIONS[(_n, "CS")] = ("v2_kmeans_p4", f"KM_n{_n}_s0")
    CONDITIONS[(_n, "0.50")] = ("v2_d0b_s0", f"D0b_n{_n}_s0")
CONDITIONS[(16, "0.35")] = ("v2_d0b_p5", "D0b_b035_n16_s0")
CONDITIONS[(16, "0.20")] = ("v2_d0b_p5", "D0b_b020_n16_s0")   # reference only
for _n, _b, _phase in ((24, "0.35", 6), (32, "0.25", 6), (24, "0.25", 6),
                       (32, "0.35", 6), (24, "0.15", 7), (32, "0.15", 7),
                       (16, "0.25", 7), (16, "0.15", 7)):
    CONDITIONS[(_n, _b)] = (f"v2_d0b_p{_phase}", f"D0b_b0{_b[2:]}_n{_n}_s0")
BETAS = ("0.50", "0.35", "0.25", "0.20", "0.15")
METRICS = ("F4", "Coverage", "Recognition", "DreamSIM", "MS-SSIM",
           "elements", "sil_cov", "R4_out", "R4_in")


def tag_of(n, label):
    return CONDITIONS[(n, label)][1]


def perceptual_path(n, label):
    return PERCEPTUAL / f"{tag_of(n, label)}.json"


def outline_strokes(n, label):
    if label == "CS":
        return None
    return semantic_init.outline_split(n, float(label))[0]


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def elements_used(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if "effective_parts" in meta:
        return sum(1 for p in meta["effective_parts"]
                   if p["name"] != "outline" and p["n_strokes"] > 0)
    parts = {row["assigned_part_name"]
             for row in rows_of(run_dir / "semantic_stroke_analysis.csv")
             if row["step"] == "0"}
    return len(parts - {"outline"})


def geometry(entry):
    """sil_cov, R4_out, R4_in, R4 for one sketch."""
    mask = np.load(SAMPLES / entry["class_name"] / f"{entry['sample_id']}.npz",
                   allow_pickle=True)["mask"] > 0
    boundary = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
    ink = load_ink(Path(entry["sketch_image"]), INK_THRESHOLD, True)
    reference = load_reference(DEFAULT_TEED, entry["class_name"], entry["sample_id"],
                               ink.shape, EDGE_THRESHOLD)
    near_ink = distance_transform_edt(~ink) <= SIGMA
    near_outline = distance_transform_edt(~boundary) <= SIGMA
    sil_cov = (boundary & near_ink).sum() / max(boundary.sum(), 1)
    out = reference & near_outline
    inner = reference & ~near_outline
    return {
        "sil_cov": float(sil_cov),
        "R4_out": float((out & near_ink).sum() / max(out.sum(), 1)),
        "R4_in": float((inner & near_ink).sum() / max(inner.sum(), 1)),
        "R4": float((reference & near_ink).sum() / max(reference.sum(), 1)),
    }


def load(n, label, cache):
    """{sample_id: {metric: value}}; None when the condition is not evaluated."""
    prefix, tag = CONDITIONS[(n, label)]
    scores_path = ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    prf_path = ANALYSIS / f"{prefix}_edge_prf.csv"
    if not scores_path.is_file() or not prf_path.is_file():
        return None
    prf = {r["sample_id"]: r for r in rows_of(prf_path)
           if r["condition"] == tag and float(r["sigma"]) == SIGMA}
    scores = {r["sample_id"]: r for r in rows_of(scores_path)}
    if len(scores) != 50 or set(scores) != set(prf):
        return None
    perceptual = {}
    if perceptual_path(n, label).is_file():
        data = json.loads(perceptual_path(n, label).read_text(encoding="utf-8"))
        perceptual = {r["sample_id"]: r for r in data["results"]}
    out = {}
    for sample, row in scores.items():
        key = (tag, sample)
        if key not in cache:
            cache[key] = geometry(row)
            cache[key]["elements"] = (None if label == "CS" else
                                      elements_used(Path(row["sketch_image"]).parent))
        geo = cache[key]
        if abs(geo["R4"] - float(prf[sample]["recall"])) > 1e-9:
            raise SystemExit(f"R4 split does not recombine for {tag} {sample}")
        p = perceptual.get(sample, {})
        out[sample] = {
            "F4": float(prf[sample]["f_score"]),
            "Coverage": float(row["coverage"]),
            "Recognition": float(row["recognition_score"]),
            "DreamSIM": p.get("dreamsim_distance"),
            "MS-SSIM": p.get("ms_ssim"),
            "elements": geo["elements"],
            "sil_cov": geo["sil_cov"],
            "R4_out": geo["R4_out"],
            "R4_in": geo["R4_in"],
        }
    return out


def mean_of(data, metric):
    values = [v[metric] for v in data.values() if v[metric] is not None]
    return st.mean(values) if len(values) == len(data) else None


def paired(data, base, metric):
    keys = [k for k in data if k in base and data[k][metric] is not None
            and base[k][metric] is not None]
    if len(keys) < 2:
        return None
    diffs = [data[k][metric] - base[k][metric] for k in keys]
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ANALYSIS / "beta_grid"))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "geometry_cache.json"
    cache = {}
    if cache_path.is_file():
        cache = {tuple(k.split("|")): v for k, v in
                 json.loads(cache_path.read_text(encoding="utf-8")).items()}

    long_rows, lines = [], []
    for n in NS:
        cs = load(n, "CS", cache)
        half = load(n, "0.50", cache)
        labels = [b for b in BETAS if (n, b) in CONDITIONS]
        lines.append(f"\n## n = {n}")
        head = f"{'beta':>5s} {'n0':>3s} " + " ".join(f"{m:>13s}" for m in METRICS)
        lines.append(head)
        for label in ["CS"] + labels:
            data = load(n, label, cache)
            if data is None:
                lines.append(f"{label:>5s}  -- not evaluated yet")
                continue
            n0 = outline_strokes(n, label)
            means = [mean_of(data, m) for m in METRICS]
            lines.append(f"{label:>5s} {'' if n0 is None else n0:>3} " + " ".join(
                f"{'—' if v is None else format(v, '.3f'):>13s}" for v in means))
            for base_label, base in (("vs CS", cs), ("vs 0.50", half)):
                if label in ("CS",) or base is None or (base is half and label == "0.50"):
                    continue
                diffs = [paired(data, base, m) for m in METRICS]
                lines.append(f"{base_label:>9s} " + " ".join(
                    f"{'—' if d is None else f'{d[0]:+.3f}±{d[1]:.3f}':>13s}"
                    for d in diffs))
            for sample, values in data.items():
                long_rows.append({"n": n, "beta": label, "n0": n0, "image": sample,
                                  **values})
    if long_rows:
        with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(long_rows[0]))
            writer.writeheader()
            writer.writerows(long_rows)
    cache_path.write_text(json.dumps({"|".join(k): v for k, v in cache.items()}),
                          encoding="utf-8")
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
