"""Summarize one v2 phase: F4, Coverage and Recognition next to the baselines.

Reads the evaluator CSVs and edge-P/R/F CSVs under outputs/analysis; runs
nothing. Every comparison is paired over the images both sides have.

Phase 1 also writes the full seed-0 D0b set for v2, ``v2_d0b_s0``: the phase-1
rerun where the duplicate rule changed the element set, the earlier run (stage 1
for n=16, the (a) rerun for n=24/32) everywhere else, where the element set
and so the run itself is unchanged. Later phases compare against that set.
"""

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path.home() / "sketch/swiftsketch/outputs/analysis"
NS = (16, 24, 32)
# Seed-0 D0b before the duplicate rule, by n: (eval prefix, tag).
OLD_D0B = {16: ("stage1", "D0b"), 24: ("rerun_stage3", "D0b"),
           32: ("rerun_stage4", "D0b")}
KMEANS_JULY = {n: ("normal", f"normal_n{n}") for n in NS}
V2_S0 = {n: ("v2_d0b_s0", f"D0b_n{n}_s0") for n in NS}


def load(prefix, tag):
    """{sample_id: {F4, cov, rec}}; missing files give an empty dict."""
    scores = ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    prf = ANALYSIS / f"{prefix}_edge_prf.csv"
    if not scores.is_file() or not prf.is_file():
        return {}
    out = {}
    with scores.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            out[row["sample_id"]] = {"cov": float(row["coverage"]),
                                     "rec": float(row["recognition_score"])}
    with prf.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (row["condition"] == tag and float(row["sigma"]) == 4.0
                    and row["sample_id"] in out):
                out[row["sample_id"]]["F4"] = float(row["f_score"])
    return {key: value for key, value in out.items() if "F4" in value}


def line(label, data, base=None):
    keys = sorted(set(data) & set(base)) if base else sorted(data)
    if not keys:
        return f"{label:34s}   (no data)"
    text = f"{label:34s} {len(keys):3d}"
    for metric in ("F4", "cov", "rec"):
        text += f" {st.mean(data[k][metric] for k in keys):7.3f}"
    if base:
        for metric in ("F4", "cov", "rec"):
            diffs = [data[k][metric] - base[k][metric] for k in keys]
            se = st.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else 0.0
            text += f"  Δ{metric} {st.mean(diffs):+.3f}±{se:.3f}"
    return text


def header(title, base_label=None):
    extra = f"   paired Δ vs {base_label} (mean ± se)" if base_label else ""
    return f"\n## {title}\n{'':34s} {'n':>3s} {'F4':>7s} {'Cov':>7s} {'Recog':>7s}{extra}"


def build_v2_s0():
    """Merge the phase-1 reruns over the unchanged seed-0 runs."""
    out_dir = ANALYSIS / "v2_d0b_s0_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    prf_rows = []
    for n in NS:
        new_prefix, new_tag = "v2_d0b_p1", f"D0b_n{n}_s0"
        old_prefix, old_tag = OLD_D0B[n]
        new_rows = _rows(ANALYSIS / f"{new_prefix}_eval/{new_tag}_scores.csv")
        replaced = {row["sample_id"] for row in new_rows}
        old_rows = [row for row in _rows(ANALYSIS / f"{old_prefix}_eval/{old_tag}_scores.csv")
                    if row["sample_id"] not in replaced]
        rows = old_rows + new_rows
        if not rows:
            continue
        with (out_dir / f"D0b_n{n}_s0_scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for prefix, tag, keep in ((new_prefix, new_tag, lambda s: True),
                                  (old_prefix, old_tag, lambda s: s not in replaced)):
            for row in _rows(ANALYSIS / f"{prefix}_edge_prf.csv"):
                if row["condition"] == tag and keep(row["sample_id"]):
                    prf_rows.append({**row, "condition": f"D0b_n{n}_s0"})
    if prf_rows:
        with (ANALYSIS / "v2_d0b_s0_edge_prf.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(prf_rows[0]))
            writer.writeheader()
            writer.writerows(prf_rows)


def _rows(path):
    if not Path(path).is_file():
        return []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, required=True)
    phase = parser.parse_args(argv).phase
    out = []
    if phase == 1:
        for n in NS:
            new = load("v2_d0b_p1", f"D0b_n{n}_s0")
            old = load(*OLD_D0B[n])
            out.append(header(f"n={n}: rerun images, duplicate rule vs before", "before"))
            out.append(line("before (same images)", {k: old[k] for k in new if k in old}))
            out.append(line("duplicate rule", new, {k: old[k] for k in new if k in old}))
        build_v2_s0()
        for n in NS:
            v2 = load(*V2_S0[n])
            old = load(*OLD_D0B[n])
            out.append(header(f"n={n}: full 50, v2 seed-0 set vs before", "before"))
            out.append(line("before", old))
            out.append(line("v2 (duplicate rule)", v2, old))
    elif phase == 2:
        for n in NS:
            v2 = load(*V2_S0[n])
            out.append(header(f"n={n}: K-Means + geometry loss", "D0b v2"))
            out.append(line("D0b v2", v2))
            out.append(line("K-Means (July)", load(*KMEANS_JULY[n]), v2))
            out.append(line("K-Means + geo (elements)", load("v2_kmgeo_p2", f"KMgeo_n{n}_s0"), v2))
    elif phase == 3:
        for n in NS:
            seeds = {0: load(*V2_S0[n])}
            for seed in (1, 2):
                seeds[seed] = load("v2_d0b_p3", f"D0b_n{n}_s{seed}")
            out.append(header(f"n={n}: D0b v2 by seed", "seed 0"))
            for seed, data in seeds.items():
                out.append(line(f"seed {seed}", data, seeds[0] if seed else None))
            out.append(line("3-seed mean", _mean_over(seeds.values())))
    elif phase == 4:
        for n in NS:
            out.append(header(f"n={n}: K-Means (no geometry loss) vs D0b v2, per seed", "D0b v2 same seed"))
            out.append(line("K-Means (July, seed 0)", load(*KMEANS_JULY[n])))
            for seed in (0, 1, 2):
                d0b = load(*V2_S0[n]) if seed == 0 else load("v2_d0b_p3", f"D0b_n{n}_s{seed}")
                km = load("v2_kmeans_p4", f"KM_n{n}_s{seed}")
                out.append(line(f"K-Means v2 seed {seed}", km, d0b))
            out.append(line("K-Means v2 vs July (seed 0)",
                            load("v2_kmeans_p4", f"KM_n{n}_s0"), load(*KMEANS_JULY[n])))
    elif phase == 5:
        base = load(*V2_S0[16])
        out.append(header("n=16: beta sweep", "beta 0.5 (D0b v2)"))
        out.append(line("beta 0.50", base))
        for tag, label in (("D0b_b035_n16_s0", "beta 0.35"), ("D0b_b020_n16_s0", "beta 0.20")):
            out.append(line(label, load("v2_d0b_p5", tag), base))
    print("\n".join(out))
    return 0


def _mean_over(sets):
    sets = [s for s in sets if s]
    keys = set.intersection(*(set(s) for s in sets)) if sets else set()
    return {k: {m: st.mean(s[k][m] for s in sets) for m in ("F4", "cov", "rec")}
            for k in keys}


if __name__ == "__main__":
    sys.exit(main())
