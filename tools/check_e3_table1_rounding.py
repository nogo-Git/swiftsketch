"""Table 1 values rounded straight to 3 decimals, and where rounding via 4 decimals differs.

Table 1 comes from tools/compare_kmeans_d0b_v2.py
(outputs/analysis/perceptual_v2/kmeans_vs_d0b_summary.txt), which prints each
mean and its SD over seeds with 4 decimals. This script recomputes, for
ControlSketch (v2 K-Means) and D0b v2 (proposed), n = 16/24/32, seeds 0-2, the
mean over seeds of the per-seed 50-image means and the SD of those 3 per-seed
means, from the same evaluator CSVs, edge-P/R/F CSVs and DreamSIM/MS-SSIM JSONs.
It checks them against the table-1 per-image CSV and summary, and writes:

    outputs/analysis/check_e3/table1_rounding.csv   one row per (method, n, metric, statistic)
    outputs/analysis/check_e3/table1_rounding.txt   the table and the values that change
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
METHODS = ("ControlSketch", "D0b v2")
# name here: column of kmeans_vs_d0b_summary.txt / kmeans_vs_d0b_per_image.csv
METRICS = {"P4": "P4", "R4": "R4", "F4": "F4", "Recognition": "rec",
           "DreamSIM": "dreamsim", "MS-SSIM": "ms_ssim"}


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sources(method, n, seed):
    """(scores CSV, edge-P/R/F CSV, perceptual JSON, tag), as in compare_kmeans_d0b_v2.py."""
    if method == "ControlSketch":
        tag, prefix = f"KM_n{n}_s{seed}", "v2_kmeans_p4"
    else:
        tag, prefix = f"D0b_n{n}_s{seed}", "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
    return (ANALYSIS / f"{prefix}_eval/{tag}_scores.csv", ANALYSIS / f"{prefix}_edge_prf.csv",
            ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json", tag)


def load(method, n, seed):
    scores, prf, perceptual, tag = sources(method, n, seed)
    out = {}
    for row in rows_of(scores):
        out[row["sample_id"]] = {"sketch": row["sketch_image"],
                                 "Recognition": float(row["recognition_score"])}
    for row in rows_of(prf):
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


def half_up(value, digits):
    """Round the exact decimal value of a float (or a decimal string) half up."""
    return str(Decimal(value if isinstance(value, str) else repr(value))
               .quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def table1_summary():
    """{(method, n, column): (mean string, sd string)} from kmeans_vs_d0b_summary.txt."""
    out, n = {}, None
    text = (ANALYSIS / "perceptual_v2/kmeans_vs_d0b_summary.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        match = re.match(r"## n=(\d+)", line)
        if match:
            n = int(match.group(1))
            continue
        parts = line.split()
        if n and parts and parts[0] in METRICS.values():
            for method, cell in zip(METHODS, parts[1:3]):
                out[(method, n, parts[0])] = tuple(cell.split("±"))
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {(m, n, s): load(m, n, s) for m in METHODS for n in NS for s in SEEDS}
    summary = table1_summary()
    per_image = {(r["method"], int(r["n"]), int(r["seed"]), r["sample_id"]): r
                 for r in rows_of(ANALYSIS / "perceptual_v2/kmeans_vs_d0b_per_image.csv")}
    max_dev = max(abs(float(per_image[(m, n, s, k)][col]) - item[name])
                  for (m, n, s), runs in data.items() for k, item in runs.items()
                  for name, col in METRICS.items())
    same_sketch = sum(per_image[(m, n, s, k)]["sketch_image"] == item["sketch"]
                      for (m, n, s), runs in data.items() for k, item in runs.items())

    rows = []
    for method in METHODS:
        for n in NS:
            keys = sorted(set.intersection(*(set(data[(method, n, s)]) for s in SEEDS)))
            for name, col in METRICS.items():
                per_seed = [st.mean(data[(method, n, s)][k][name] for k in keys) for s in SEEDS]
                printed = dict(zip(("mean", "sd"), summary[(method, n, col)]))
                for stat, value in (("mean", st.mean(per_seed)), ("sd", st.stdev(per_seed))):
                    four = f"{value:.4f}"                  # what compare_kmeans_d0b_v2.py prints
                    rows.append({"method": method, "n": n, "metric": name, "statistic": stat,
                                 "raw": repr(value), "table1_4dp": printed[stat],
                                 "table1_4dp_reproduced": four == printed[stat],
                                 "double_rounded_3dp": half_up(four, 3),
                                 "direct_3dp": half_up(value, 3),
                                 "sd_ddof0": repr(st.pstdev(per_seed)) if stat == "sd" else "",
                                 "per_seed_means": " ".join(repr(v) for v in per_seed)})
    for row in rows:
        row["changes"] = row["double_rounded_3dp"] != row["direct_3dp"]

    lines = [f"runs: {len(data)} run sets x 50 images; vs kmeans_vs_d0b_per_image.csv: "
             f"same sketch {same_sketch}/{len(data) * 50}, max |value difference| {max_dev:.3g}",
             f"table-1 4-decimal values reproduced: "
             f"{sum(r['table1_4dp_reproduced'] for r in rows)}/{len(rows)}",
             "SD: statistics.stdev of the 3 per-seed means (sample SD, ddof = 1)",
             "", f"{'method':14s} {'n':>3s} {'metric':12s} {'mean (raw)':>14s} {'3dp':>6s}"
             f" {'SD ddof=1 (raw)':>16s} {'3dp':>6s} {'SD ddof=0 (raw)':>16s}"]
    by_key = {(r["method"], r["n"], r["metric"], r["statistic"]): r for r in rows}
    for method in METHODS:
        for n in NS:
            for name in METRICS:
                mean, sd = by_key[(method, n, name, "mean")], by_key[(method, n, name, "sd")]
                lines.append(f"{method:14s} {n:>3d} {name:12s} {float(mean['raw']):14.10f}"
                             f" {mean['direct_3dp']:>6s} {float(sd['raw']):16.10f}"
                             f" {sd['direct_3dp']:>6s} {float(sd['sd_ddof0']):16.10f}")
    changed = [r for r in rows if r["changes"]]
    lines += ["", f"values that change when rounded via 4 decimals: {len(changed)}"]
    for r in changed:
        lines.append(f"  {r['method']:14s} n={r['n']:<3d} {r['metric']:12s} {r['statistic']:4s}"
                     f" raw {float(r['raw']):.10f}  {r['table1_4dp']} -> {r['double_rounded_3dp']}"
                     f"  correct {r['direct_3dp']}")

    with (OUT_DIR / "table1_rounding.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = "\n".join(lines)
    (OUT_DIR / "table1_rounding.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
