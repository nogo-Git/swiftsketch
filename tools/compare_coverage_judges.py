"""Coverage judged by Qwen3-VL-8B next to the existing Qwen2.5-VL-7B judgements.

Runs: ControlSketch (v2 K-Means) and D0b v2, n=16/24/32, seeds 0-2 (table 1).
Inputs:
    outputs/analysis/qwen3vl_coverage/all_scores.csv     tools/evaluate_coverage_vlm.py
    the Qwen2.5 scores CSVs that compare_kmeans_d0b_v2.py reads, and their detail JSONs
Writes under outputs/analysis/qwen3vl_coverage/:
    {tag}_scores.csv          the Qwen3 rows split back per run
    per_sketch.csv            one row per (run, image): both coverages and denominators
    element_judgements.csv    one row per (run, image, element): both judges' 0/1 calls
    disagreements.txt         the sketches whose Coverage differs most between judges
    summary.txt               the tables
"""

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy import stats

ANALYSIS = Path.home() / "sketch/swiftsketch/outputs/analysis"
OUT = ANALYSIS / "qwen3vl_coverage"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
METHODS = ("ControlSketch", "D0b v2")
N_EXAMPLES = 10


def tag_of(method, n, seed):
    return f"KM_n{n}_s{seed}" if method == "ControlSketch" else f"D0b_n{n}_s{seed}"


def qwen25_csv(method, n, seed):
    tag = tag_of(method, n, seed)
    if method == "ControlSketch":
        return ANALYSIS / f"v2_kmeans_p4_eval/{tag}_scores.csv"
    return ANALYSIS / f"{'v2_d0b_s0' if seed == 0 else 'v2_d0b_p3'}_eval/{tag}_scores.csv"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_detail(path):
    detail = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"elements": detail["commonsense_elements"],
            "vis": {k: int(v > 0) for k, v in detail["reference_visibility"].items()},
            "rep": {k: int(v > 0) for k, v in detail["sketch_representation"].items()},
            "cov": detail["scores"]["visible_element_coverage"],
            "sketch": detail["sketch_image"], "model": detail["model_info"]["representation_vlm"]}


def load():
    """data[judge][(method, n, seed)][sample_id] -> detail dict."""
    q3_rows = defaultdict(list)
    for row in read_csv(OUT / "all_scores.csv"):
        q3_rows[row.pop("tag")].append(row)
    data = {"Qwen2.5": {}, "Qwen3": {}}
    for method in METHODS:
        for n in NS:
            for seed in SEEDS:
                key, tag = (method, n, seed), tag_of(method, n, seed)
                rows = q3_rows[tag]
                with (OUT / f"{tag}_scores.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                for judge, judge_rows in (("Qwen2.5", read_csv(qwen25_csv(*key))), ("Qwen3", rows)):
                    runs = {}
                    for row in judge_rows:
                        detail = load_detail(row["detail_json"])
                        if detail["sketch"] != row["sketch_image"]:
                            raise ValueError(f"{judge} {tag} {row['sample_id']}: detail is for another sketch")
                        if abs(detail["cov"] - float(row["coverage"])) > 1e-12:
                            raise ValueError(f"{judge} {tag} {row['sample_id']}: coverage mismatch")
                        runs[row["sample_id"]] = detail
                    if len(runs) != 50:
                        raise ValueError(f"{judge} {tag}: {len(runs)} images, expected 50")
                    data[judge][key] = runs
    return data


def kappa(pairs):
    pairs = list(pairs)
    total = len(pairs)
    agree = sum(a == b for a, b in pairs) / total
    pa, pb = sum(a for a, _ in pairs) / total, sum(b for _, b in pairs) / total
    expected = pa * pb + (1 - pa) * (1 - pb)
    k = (agree - expected) / (1 - expected) if expected < 1 else float("nan")
    both1 = sum(a and b for a, b in pairs)
    only_a = sum(a and not b for a, b in pairs)
    only_b = sum(b and not a for a, b in pairs)
    return {"n": total, "agree": agree, "kappa": k, "rate_a": pa, "rate_b": pb,
            "both1": both1, "only_a": only_a, "only_b": only_b,
            "both0": total - both1 - only_a - only_b}


def fmt_kappa(label, r):
    return (f"{label:44s} n={r['n']:6d}  agree={r['agree']:.4f}  κ={r['kappa']:.4f}  "
            f"P(1) Qwen2.5={r['rate_a']:.3f} Qwen3={r['rate_b']:.3f}  "
            f"[both1 {r['both1']}, only2.5 {r['only_a']}, only3 {r['only_b']}, both0 {r['both0']}]")


def coverage_tables(data, judge, lines):
    lines.append(f"\n## Coverage, judge = {judge}")
    lines.append(f"{'n':>3s} {'ControlSketch mean±sd(seed)':>28s} {'D0b v2 mean±sd(seed)':>22s}"
                 f" {'Δ(D0b−CS) mean':>15s} {'se50':>7s} {'t':>6s} {'p':>8s} {'D0b>CS /50':>11s}")
    for n in NS:
        cells = []
        for method in METHODS:
            per_seed = [st.mean(d["cov"] for d in data[judge][(method, n, s)].values()) for s in SEEDS]
            cells.append(f"{st.mean(per_seed):.4f}±{st.stdev(per_seed):.4f}")
        keys = sorted(data[judge][("ControlSketch", n, 0)])
        per_image = [st.mean(data[judge][("D0b v2", n, s)][k]["cov"] - data[judge][("ControlSketch", n, s)][k]["cov"]
                             for s in SEEDS) for k in keys]
        mean, se = st.mean(per_image), st.stdev(per_image) / len(per_image) ** 0.5
        t, p = stats.ttest_1samp(per_image, 0.0)
        wins = sum(d > 0 for d in per_image)
        lines.append(f"{n:3d} {cells[0]:>28s} {cells[1]:>22s} {mean:+15.4f} {se:7.4f} {t:6.2f} {p:8.4f} {wins:6d}/{len(keys)}")


def main():
    data = load()
    lines = [f"Judges: {data['Qwen2.5'][('ControlSketch', 16, 0)]['airplane_0']['model']}  vs  "
             f"{data['Qwen3'][('ControlSketch', 16, 0)]['airplane_0']['model']}",
             "Δ: per image the 3 seeds are averaged, then mean ± standard error over the 50 images."]
    for judge in ("Qwen2.5", "Qwen3"):
        coverage_tables(data, judge, lines)

    # Visibility: one call per reference, shared by every run. Check that, then compare.
    visibility = {}
    for judge in ("Qwen2.5", "Qwen3"):
        for key, runs in data[judge].items():
            for sample_id, d in runs.items():
                previous = visibility.setdefault((judge, sample_id), d["vis"])
                if previous != d["vis"]:
                    raise ValueError(f"{judge} {sample_id}: visibility differs between runs")
    samples = sorted({s for _, s in visibility})
    elements = {s: data["Qwen2.5"][("ControlSketch", 16, 0)][s]["elements"] for s in samples}

    lines.append("\n## Element-level agreement (Qwen2.5 vs Qwen3)")
    vis_pairs = [(visibility[("Qwen2.5", s)][e], visibility[("Qwen3", s)][e]) for s in samples for e in elements[s]]
    lines.append(fmt_kappa("visibility (reference, 50 images)", kappa(vis_pairs)))
    rows = []
    for method in METHODS:
        for n in NS:
            for seed in SEEDS:
                for s in samples:
                    a, b = data["Qwen2.5"][(method, n, seed)][s], data["Qwen3"][(method, n, seed)][s]
                    for e in elements[s]:
                        rows.append({"method": method, "n": n, "seed": seed, "sample_id": s, "element": e,
                                     "vis_q25": a["vis"][e], "vis_q3": b["vis"][e],
                                     "rep_q25": a["rep"][e], "rep_q3": b["rep"][e]})
    lines.append(fmt_kappa("representation (sketch, all elements)", kappa((r["rep_q25"], r["rep_q3"]) for r in rows)))
    both_visible = [r for r in rows if r["vis_q25"] and r["vis_q3"]]
    lines.append(fmt_kappa("representation (visible under both judges)",
                           kappa((r["rep_q25"], r["rep_q3"]) for r in both_visible)))
    lines.append(fmt_kappa("numerator (visible ∧ represented)",
                           kappa((r["vis_q25"] & r["rep_q25"], r["vis_q3"] & r["rep_q3"]) for r in rows)))
    for method in METHODS:
        for n in NS:
            sub = [r for r in both_visible if r["method"] == method and r["n"] == n]
            lines.append(fmt_kappa(f"  representation, both visible, {method} n={n}",
                                   kappa((r["rep_q25"], r["rep_q3"]) for r in sub)))

    # Per-element-name representation agreement, worst first.
    by_element = defaultdict(list)
    for r in both_visible:
        by_element[r["element"]].append((r["rep_q25"], r["rep_q3"]))
    lines.append("\n  lowest representation agreement by element name (≥30 judgements, both visible):")
    worst = sorted((kappa(p)["agree"], e, kappa(p)) for e, p in by_element.items() if len(p) >= 30)[:12]
    for _, e, r in worst:
        lines.append(f"    {e:28s} n={r['n']:4d} agree={r['agree']:.3f} P(1) 2.5={r['rate_a']:.3f} 3={r['rate_b']:.3f}")

    # Denominator.
    lines.append("\n## Denominator: elements judged visible in the reference (50 images)")
    den = {j: [sum(visibility[(j, s)].values()) for s in samples] for j in ("Qwen2.5", "Qwen3")}
    total = [len(elements[s]) for s in samples]
    diff = [b - a for a, b in zip(den["Qwen2.5"], den["Qwen3"])]
    for j in ("Qwen2.5", "Qwen3"):
        lines.append(f"  {j:8s} mean {st.mean(den[j]):.2f}  sd {st.stdev(den[j]):.2f}  sum {sum(den[j])}"
                     f"  / {sum(total)} candidates ({sum(den[j]) / sum(total):.3f})")
    lines.append(f"  Qwen3 − Qwen2.5 per image: mean {st.mean(diff):+.2f}, more {sum(d > 0 for d in diff)},"
                 f" same {sum(d == 0 for d in diff)}, fewer {sum(d < 0 for d in diff)}, range [{min(diff)}, {max(diff)}]")
    lines.append(f"  identical visible set: {sum(visibility[('Qwen2.5', s)] == visibility[('Qwen3', s)] for s in samples)}/50")
    vis_only = defaultdict(lambda: [0, 0])
    for s in samples:
        for e in elements[s]:
            a, b = visibility[("Qwen2.5", s)][e], visibility[("Qwen3", s)][e]
            if a != b:
                vis_only[e][0 if a else 1] += 1
    lines.append("  elements whose visibility differs (only Qwen2.5 / only Qwen3): " + ", ".join(
        f"{e} {v[0]}/{v[1]}" for e, v in sorted(vis_only.items(), key=lambda kv: -sum(kv[1]))[:15]))

    # Coverage correlation.
    lines.append("\n## Coverage correlation between judges")
    sketch_rows = []
    for method in METHODS:
        for n in NS:
            for seed in SEEDS:
                for s in samples:
                    a, b = data["Qwen2.5"][(method, n, seed)][s], data["Qwen3"][(method, n, seed)][s]
                    sketch_rows.append({"method": method, "n": n, "seed": seed, "sample_id": s,
                                        "class_name": s.rsplit("_", 1)[0],
                                        "cov_q25": a["cov"], "cov_q3": b["cov"],
                                        "den_q25": sum(a["vis"].values()), "den_q3": sum(b["vis"].values()),
                                        "num_q25": sum(a["vis"][e] & a["rep"][e] for e in elements[s]),
                                        "num_q3": sum(b["vis"][e] & b["rep"][e] for e in elements[s]),
                                        "sketch": a["sketch"]})

    def corr(label, x, y):
        lines.append(f"  {label:52s} n={len(x):4d}  Pearson r={stats.pearsonr(x, y)[0]:.3f}"
                     f"  Spearman ρ={stats.spearmanr(x, y)[0]:.3f}")

    corr("per sketch (18 runs × 50)", [r["cov_q25"] for r in sketch_rows], [r["cov_q3"] for r in sketch_rows])
    image_mean = defaultdict(lambda: defaultdict(list))
    for r in sketch_rows:
        for j in ("q25", "q3"):
            image_mean[(r["method"], r["n"], r["sample_id"])][j].append(r[f"cov_{j}"])
    keys = sorted(image_mean)
    corr("per image, 3 seeds averaged (2 methods × 3 n × 50)",
         [st.mean(image_mean[k]["q25"]) for k in keys], [st.mean(image_mean[k]["q3"]) for k in keys])
    for method in METHODS:
        for n in NS:
            sub = [k for k in keys if k[0] == method and k[1] == n]
            corr(f"  per image, {method} n={n}",
                 [st.mean(image_mean[k]["q25"]) for k in sub], [st.mean(image_mean[k]["q3"]) for k in sub])
    for n in NS:
        delta = {j: [st.mean(image_mean[("D0b v2", n, s)][j]) - st.mean(image_mean[("ControlSketch", n, s)][j])
                     for s in samples] for j in ("q25", "q3")}
        corr(f"per-image Δ(D0b−CS), n={n}", delta["q25"], delta["q3"])
        sign = sum((a > 0) == (b > 0) and a != 0 and b != 0 for a, b in zip(delta["q25"], delta["q3"]))
        lines.append(f"    same non-zero sign of Δ: {sign}/50")

    with (OUT / "per_sketch.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sketch_rows[0]))
        writer.writeheader()
        writer.writerows(sketch_rows)
    with (OUT / "element_judgements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Disagreement examples: largest |Δcoverage|, at most one per image, both methods represented.
    ranked = sorted(sketch_rows, key=lambda r: -abs(r["cov_q3"] - r["cov_q25"]))
    picked, seen = [], set()
    for r in ranked:
        if r["sample_id"] in seen:
            continue
        picked.append(r)
        seen.add(r["sample_id"])
        if len(picked) == N_EXAMPLES:
            break
    ex = ["Sketches with the largest |Coverage(Qwen3) − Coverage(Qwen2.5)|, one per image.",
          "V = visible in reference, R = represented in sketch; '2.5/3' gives each judge's call.\n"]
    for r in picked:
        key = (r["method"], r["n"], r["seed"])
        a, b = data["Qwen2.5"][key][r["sample_id"]], data["Qwen3"][key][r["sample_id"]]
        ex.append(f"### {r['sample_id']}  {r['method']} n={r['n']} seed={r['seed']}  "
                  f"Coverage 2.5={r['cov_q25']:.3f} ({r['num_q25']}/{r['den_q25']})  "
                  f"3={r['cov_q3']:.3f} ({r['num_q3']}/{r['den_q3']})")
        ex.append(f"    {r['sketch']}")
        for e in elements[r["sample_id"]]:
            va, vb, ra, rb = a["vis"][e], b["vis"][e], a["rep"][e], b["rep"][e]
            mark = "  <-" if (va, ra) != (vb, rb) else ""
            ex.append(f"    {e:26s} V {va}/{vb}  R {ra}/{rb}{mark}")
        ex.append("")
    (OUT / "disagreements.txt").write_text("\n".join(ex) + "\n", encoding="utf-8")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
