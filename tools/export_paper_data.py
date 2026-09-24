"""Emit the tables behind the write-up as CSV, one file per table.

Read only. Everything comes from the evaluator output, the edge-metric CSVs and
the committed configuration; no run or evaluator is invoked.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

from element_analysis_common import write_csv  # noqa: E402
from element_weight_table import (  # noqa: E402
    is_thin, load_mask_verification, load_weight_table,
)

ANALYSIS = ROOT / "outputs/analysis"
DEFAULT_OUTPUT = ANALYSIS / "paper_data"
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower",
           "guitar", "horse", "house", "rabbit", "teapot")
CONDITIONS = ("D0", "D0b", "D1")
SEED0_STAGE = {16: "stage1", 24: "stage3", 32: "stage4"}
METRICS = ("coverage", "recognition_score", "final_score",
           "F2", "F4", "dreamsim", "silhouette_covered")


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def per_image(n, condition, seed):
    """Every metric for one (n, condition, seed), keyed by image."""
    stage = SEED0_STAGE[n]
    if seed == 0:
        scores = ANALYSIS / f"{stage}_eval/{condition}_scores.csv"
        dream = ANALYSIS / f"{stage}_eval/{condition}_dreamsim.json"
        prf, sil, tag = f"{stage}_edge_prf.csv", f"{stage}_silhouette_share.csv", condition
    else:
        bucket = "stage6" if n == 32 else "stage5"
        tag = f"{condition}_n{n}_s{seed}"
        scores = ANALYSIS / f"{bucket}_eval/{tag}_scores.csv"
        dream = ANALYSIS / f"{bucket}_eval/{tag}_dreamsim.json"
        prf, sil = f"{bucket}_edge_prf.csv", None
    if not Path(scores).is_file():
        return None

    out = {}
    for row in _rows(scores):
        key = Path(row["reference_image"]).parents[1].name
        out[key] = {
            "class_name": row["class_name"],
            "coverage": float(row["coverage"]),
            "recognition_score": float(row["recognition_score"]),
            "final_score": float(row["final_score"]),
        }
    for item in json.loads(Path(dream).read_text(encoding="utf-8"))["results"]:
        out.setdefault(item["sample_id"], {})["dreamsim"] = float(
            item["dreamsim_distance"])
    for row in _rows(ANALYSIS / prf):
        if row["condition"] == tag and float(row["sigma"]) in (2.0, 4.0):
            name = "F2" if float(row["sigma"]) == 2.0 else "F4"
            out.setdefault(row["sample_id"], {})[name] = float(row["f_score"])
    if sil:
        for row in _rows(ANALYSIS / sil):
            if row["condition"] == tag:
                out.setdefault(row["sample_id"], {})["silhouette_covered"] = (
                    float(row["silhouette_covered"]))
    return out


def collect():
    data = {}
    for n in (16, 24, 32):
        for condition in CONDITIONS:
            for seed in (0, 1, 2):
                images = per_image(n, condition, seed)
                if images:
                    data[(n, condition, seed)] = images
    return data


def pooled_sd(a, b):
    parts = [st.stdev(x) for x in (a, b) if len(x) > 1]
    return math.sqrt(sum(s * s for s in parts) / len(parts)) if parts else float("nan")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = collect()
    written = []

    # 1a. one row per (n, condition, seed)
    rows = []
    for (n, condition, seed), images in sorted(data.items()):
        row = {"n": n, "condition": condition, "seed": seed,
               "n_images": len(images)}
        for metric in METRICS:
            values = [v[metric] for v in images.values() if metric in v]
            row[metric] = round(sum(values) / len(values), 6) if values else ""
        rows.append(row)
    write_csv(out_dir / "main_table_per_seed.csv", rows)
    written.append("main_table_per_seed.csv")

    # 1b. mean / sd / seed count
    summary = []
    for n in (16, 24, 32):
        for condition in CONDITIONS:
            seeds = [s for s in (0, 1, 2) if (n, condition, s) in data]
            row = {"n": n, "condition": condition, "n_seeds": len(seeds)}
            for metric in METRICS:
                values = []
                for seed in seeds:
                    per = [v[metric] for v in data[(n, condition, seed)].values()
                           if metric in v]
                    if per:
                        values.append(sum(per) / len(per))
                row[f"{metric}_mean"] = round(st.mean(values), 6) if values else ""
                row[f"{metric}_sd"] = (
                    round(st.stdev(values), 6) if len(values) > 1 else "")
            summary.append(row)
    write_csv(out_dir / "main_table_summary.csv", summary)
    written.append("main_table_summary.csv")

    # 2. effect size against D0
    from scipy.stats import wilcoxon
    effects = []
    for n in (16, 24, 32):
        base_seeds = [s for s in (0, 1, 2) if (n, "D0", s) in data]
        for condition in ("D0b", "D1"):
            seeds = [s for s in (0, 1, 2) if (n, condition, s) in data]
            shared = [s for s in seeds if s in base_seeds]
            for metric in METRICS:
                def seed_means(cond, which):
                    out = []
                    for seed in which:
                        per = [v[metric] for v in data[(n, cond, seed)].values()
                               if metric in v]
                        if per:
                            out.append(sum(per) / len(per))
                    return out
                a, b = seed_means(condition, seeds), seed_means("D0", base_seeds)
                if not a or not b:
                    continue
                paired_a, paired_b = [], []
                for seed in shared:
                    left, right = data[(n, condition, seed)], data[(n, "D0", seed)]
                    for key in sorted(set(left) & set(right)):
                        if metric in left[key] and metric in right[key]:
                            paired_a.append(left[key][metric])
                            paired_b.append(right[key][metric])
                spread = pooled_sd(a, b)
                delta = st.mean(a) - st.mean(b)
                p = (wilcoxon(paired_a, paired_b).pvalue
                     if len(paired_a) > 10 and paired_a != paired_b else "")
                effects.append({
                    "n": n, "condition": condition, "metric": metric,
                    "mean": round(st.mean(a), 6),
                    "d0_mean": round(st.mean(b), 6),
                    "delta": round(delta, 6),
                    "pooled_sd": "" if math.isnan(spread) else round(spread, 6),
                    "delta_over_sd": ("" if math.isnan(spread) or spread == 0
                                      else round(delta / spread, 3)),
                    "n_seeds": len(seeds), "n_seeds_d0": len(base_seeds),
                    "n_paired_images": len(paired_a),
                    "wilcoxon_p": p,
                })
    write_csv(out_dir / "effect_size_vs_d0.csv", effects)
    written.append("effect_size_vs_d0.csv")

    # 3. retained elements per condition and class
    retained = []
    for tag, runs_root in (("n16", "output_stage1"), ("n24", "output_stage3_n"),
                           ("n32", "output_stage4_n32")):
        for path in sorted(
                (ROOT / "ControlSketch" / runs_root).glob("*/*/*/*/meta.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            retained.append({
                "n": int(tag[1:]), "condition": path.parts[-5],
                "class_name": meta["class"], "sample_id": meta["image_id"],
                "n_retained": len(meta["sam_retained_parts"]),
                "retained": "|".join(p["name"] for p in meta["sam_retained_parts"]),
            })
    write_csv(out_dir / "retained_elements.csv", retained)
    written.append("retained_elements.csv")

    # 4. coverage ceiling per class
    ceiling_rows = _rows(ANALYSIS / "coverage_ceiling.csv")
    by_class = []
    for cls in list(CLASSES) + [None]:
        subset = [r for r in ceiling_rows
                  if cls is None or r["class_name"] == cls]
        if not subset:
            continue
        def avg(key):
            return round(sum(float(r[key]) for r in subset) / len(subset), 6)
        by_class.append({
            "class_name": cls or "ALL", "n_images": len(subset),
            "denominator": avg("n_visible"),
            "excluded_context_convention": avg("n_excluded_context_convention"),
            "excluded_verification": avg("n_excluded_verification"),
            "sent_thin": avg("n_sent_thin"), "sent": avg("n_sent"),
            "ceiling": avg("ceiling"), "coverage": avg("coverage"),
            "coverage_over_ceiling": round(avg("coverage") / avg("ceiling"), 6),
        })
    write_csv(out_dir / "coverage_ceiling_by_class.csv", by_class)
    written.append("coverage_ceiling_by_class.csv")

    # 5. class-level F4, averaged over seeds
    class_f4 = []
    for n in (16, 24, 32):
        for condition in CONDITIONS:
            seeds = [s for s in (0, 1, 2) if (n, condition, s) in data]
            for cls in CLASSES:
                values = []
                for seed in seeds:
                    per = [v["F4"] for v in data[(n, condition, seed)].values()
                           if v.get("class_name") == cls and "F4" in v]
                    if per:
                        values.append(sum(per) / len(per))
                if not values:
                    continue
                class_f4.append({
                    "n": n, "condition": condition, "class_name": cls,
                    "n_seeds": len(values),
                    "f4_mean": round(st.mean(values), 6),
                    "f4_sd": round(st.stdev(values), 6) if len(values) > 1 else "",
                })
    write_csv(out_dir / "class_f4.csv", class_f4)
    written.append("class_f4.csv")

    # 6. the beta sweep
    beta_rows = []
    specs = [("D0b", 0.5, "stage1", "D0b"), ("D1", 0.5, "stage1", "D1"),
             ("D0b", 0.35, "stage2", "D0b_b035"), ("D0b", 0.20, "stage2", "D0b_b020"),
             ("D1", 0.35, "stage2", "D1_b035"), ("D1", 0.20, "stage2", "D1_b020")]
    prf = {s: _rows(ANALYSIS / f"{s}_edge_prf.csv") for s in ("stage1", "stage2")}
    sil = {s: _rows(ANALYSIS / f"{s}_silhouette_share.csv") for s in ("stage1", "stage2")}
    for condition, beta, stage, tag in specs:
        scores = _rows(ANALYSIS / f"{stage}_eval/{tag}_scores.csv")
        dream = json.loads(
            (ANALYSIS / f"{stage}_eval/{tag}_dreamsim.json").read_text())["summary"]
        def fmean(sigma):
            v = [float(r["f_score"]) for r in prf[stage]
                 if r["condition"] == tag and float(r["sigma"]) == sigma]
            return round(sum(v) / len(v), 6)
        cov = [float(r["silhouette_covered"]) for r in sil[stage]
               if r["condition"] == tag]
        beta_rows.append({
            "condition": condition, "beta": beta, "n": 16, "seed": 0,
            "coverage": round(sum(float(r["coverage"]) for r in scores) / len(scores), 6),
            "recognition_score": round(
                sum(float(r["recognition_score"]) for r in scores) / len(scores), 6),
            "final_score": round(
                sum(float(r["final_score"]) for r in scores) / len(scores), 6),
            "F2": fmean(2.0), "F4": fmean(4.0),
            "dreamsim": round(dream["mean_dreamsim_distance"], 6),
            "silhouette_covered": round(sum(cov) / len(cov), 6),
        })
    write_csv(out_dir / "beta_sweep.csv", beta_rows)
    written.append("beta_sweep.csv")

    print(f"wrote {len(written)} files to {out_dir}")
    for name in written:
        path = out_dir / name
        print(f"  {path}  ({sum(1 for _ in path.open()) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
