"""Check that tables 1 and 2 report the same proposed-method (D0b v2) values.

Table 1 comes from tools/compare_kmeans_d0b_v2.py
(outputs/analysis/perceptual_v2/kmeans_vs_d0b_summary.txt, 4 decimals); table 2
from tools/summarize_three_seeds.py (outputs/analysis/three_seeds/summary.txt,
3 decimals). This script reads the same evaluator CSVs, edge-P/R/F CSVs and
DreamSIM/MS-SSIM JSONs as both, recomputes the D0b v2 means for n = 16/24/32,
seeds 0-2, and compares them with the two summaries and the table-1 per-image CSV.
It writes nothing outside outputs/analysis/check_e3/:

    runs.csv        one row per (n, seed, image): the sketch read by each source
    values.csv      one row per (n, metric): unrounded means and every rounding
    report.txt      the checks and the table-1 / table-2 values side by side
"""

import csv
import json
import re
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
OUT_DIR = ANALYSIS / "check_e3"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
# name in this script: (column of kmeans_vs_d0b_summary.txt, column of three_seeds/summary.txt)
METRICS = {"F4": ("F4", "F4"), "P4": ("P4", "P4"), "R4": ("R4", "R4"),
           "Coverage": ("cov", "Coverage"), "Recognition": ("rec", "Recognition"),
           "DreamSIM": ("dreamsim", "DreamSIM"), "MS-SSIM": ("ms_ssim", "MS-SSIM")}
TABLE2_COLUMNS = ("F4", "P4", "R4", "Coverage", "Recognition", "DreamSIM", "MS-SSIM")


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prefix_of(seed):
    return "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"


def load(n, seed):
    """{sample_id: {metric: value, 'sketch': path}} of one D0b v2 run set."""
    tag, prefix = f"D0b_n{n}_s{seed}", prefix_of(seed)
    out = {}
    for row in rows_of(ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"):
        out[row["sample_id"]] = {"sketch": row["sketch_image"],
                                 "Coverage": float(row["coverage"]),
                                 "Recognition": float(row["recognition_score"])}
    for row in rows_of(ANALYSIS / f"{prefix}_edge_prf.csv"):
        if row["condition"] == tag and float(row["sigma"]) == 4.0:
            out[row["sample_id"]].update(F4=float(row["f_score"]), P4=float(row["precision"]),
                                         R4=float(row["recall"]))
    for row in json.loads((ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json").read_text())["results"]:
        item = out[row["sample_id"]]
        if row["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {row['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=row["dreamsim_distance"], **{"MS-SSIM": row["ms_ssim"]})
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def round_half_up(value, digits):
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def table1_summary():
    """{(n, metric): (mean string, sd string)} for D0b v2 from kmeans_vs_d0b_summary.txt."""
    out, n = {}, None
    text = (ANALYSIS / "perceptual_v2/kmeans_vs_d0b_summary.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("## n="):
            n = int(re.match(r"## n=(\d+)", line).group(1))
            continue
        parts = line.split()
        if n and parts and parts[0] in {v[0] for v in METRICS.values()}:
            mean, sd = parts[2].split("±")
            out[(n, parts[0])] = (mean, sd)
    return out


def table2_summary():
    """{(n, metric): (mean string, sd string)} for D0b from three_seeds/summary.txt."""
    out, n = {}, None
    text = (ANALYSIS / "three_seeds/summary.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        match = re.match(r"## Table 2 \(3 seeds\), n = (\d+)", line)
        if match:
            n = int(match.group(1))
        elif line.startswith("##"):
            n = None
        elif n and line.split()[:1] == ["D0b"] and "±" in line.split()[1]:
            cells = line.split()[1:]
            for name, cell in zip(TABLE2_COLUMNS, cells):
                out[(n, name)] = tuple(cell.split("±"))
    return out


def table1_per_image():
    """{(n, seed, sample_id): row} for D0b v2 from kmeans_vs_d0b_per_image.csv."""
    return {(int(r["n"]), int(r["seed"]), r["sample_id"]): r
            for r in rows_of(ANALYSIS / "perceptual_v2/kmeans_vs_d0b_per_image.csv")
            if r["method"] == "D0b v2"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {(n, s): load(n, s) for n in NS for s in SEEDS}
    t1, t2, t1_rows = table1_summary(), table2_summary(), table1_per_image()
    lines = []

    # Runs: 3 x 50 per n, distinct sketches, seed tag in the path, same as table 1's per-image CSV.
    run_rows, max_dev = [], 0.0
    for n in NS:
        ids = [set(data[(n, s)]) for s in SEEDS]
        sketches = [data[(n, s)][k]["sketch"] for s in SEEDS for k in data[(n, s)]]
        metas = {(s, k): json.loads((Path(v["sketch"]).parent / "meta.json").read_text())
                 for s in SEEDS for k, v in data[(n, s)].items()}
        seed_ok = all(m["seed"] == s and m["n"] == n for (s, _), m in metas.items())
        lines.append(f"n={n}: images per seed {[len(i) for i in ids]}, same 50 ids in all seeds "
                     f"{ids[0] == ids[1] == ids[2]}, distinct sketches {len(set(sketches))}, "
                     f"meta.json seed/n match in all {len(metas)} runs {seed_ok}")
        for s in SEEDS:
            dirs = {str(Path(v["sketch"]).parents[3]) for v in data[(n, s)].values()}
            lines.append(f"    seed {s}: {', '.join(sorted(dirs))}")
        for s in SEEDS:
            for k, item in sorted(data[(n, s)].items()):
                ref = t1_rows[(n, s, k)]
                for name, (col1, _) in METRICS.items():
                    max_dev = max(max_dev, abs(float(ref[col1]) - item[name]))
                run_rows.append({"n": n, "seed": s, "sample_id": k, "sketch": item["sketch"],
                                 "table1_sketch": ref["sketch_image"],
                                 "same_sketch": ref["sketch_image"] == item["sketch"]})
    lines.append(f"runs read here vs table-1 per-image CSV: same sketch in all "
                 f"{sum(r['same_sketch'] for r in run_rows)}/{len(run_rows)} rows, "
                 f"max |value difference| {max_dev:.3g}")
    lines.append("table-2 script reads the same files (sources('D0b') = v2_d0b_s0 / v2_d0b_p3 "
                 "and perceptual_v2/D0b_n*_s*_dreamsim.json)")

    value_rows = []
    lines.append("\nD0b v2 (proposed), 50 images x 3 seeds")
    lines.append(f"{'n':>3s} {'metric':12s} {'seed-first mean':>16s} {'150 pooled':>16s} "
                 f"{'T1 (4dp)':>9s} {'T1→3dp':>7s} {'T2 (3dp)':>9s} {'direct 3dp':>10s} {'':4s}")
    for n in NS:
        for name, (col1, col2) in METRICS.items():
            per_seed = [st.mean(v[name] for v in data[(n, s)].values()) for s in SEEDS]
            seed_first = st.mean(per_seed)
            pooled = st.mean(v[name] for s in SEEDS for v in data[(n, s)].values())
            t1_mean, t2_mean = t1[(n, col1)][0], t2[(n, col2)][0]
            t1_3dp = str(round_half_up(float(t1_mean), 3))     # 4-decimal value rounded again
            direct = str(round_half_up(seed_first, 3))
            ok = t1_3dp == t2_mean
            value_rows.append({"n": n, "metric": name, "seed_first_mean": repr(seed_first),
                               "pooled_150_mean": repr(pooled),
                               "per_seed_means": " ".join(f"{m:.6f}" for m in per_seed),
                               "sd_over_seeds": repr(st.stdev(per_seed)),
                               "table1_4dp": t1_mean, "table1_rounded_to_3dp": t1_3dp,
                               "table2_3dp": t2_mean, "direct_3dp_half_up": direct,
                               "truncated_3dp": f"{int(seed_first * 1000) / 1000:.3f}",
                               "t1_matches_t2": ok})
            lines.append(f"{n:>3d} {name:12s} {seed_first:16.10f} {pooled:16.10f} {t1_mean:>9s} "
                         f"{t1_3dp:>7s} {t2_mean:>9s} {direct:>10s} {'' if ok else 'DIFF'}")

    with (OUT_DIR / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    with (OUT_DIR / "values.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(value_rows[0]))
        writer.writeheader()
        writer.writerows(value_rows)
    text = "\n".join(lines)
    (OUT_DIR / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
