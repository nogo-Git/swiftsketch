"""Stroke allocation of C2 (uniform weights) against the proposed method.

For each of the 50 images: the number of initial strokes each element gets in
the proposed method (the run of v2_d0b_s0, the set Table 3 scores) and in C2.
The proposed run's allocation is read from meta.json effective_parts, or, for
the stage-1 runs written before effective_parts existed, from step 0 of
semantic_stroke_analysis.csv (the initial assignment of every stroke). The
outline strokes are fixed by beta and listed separately.

    moved   strokes C2 gives to a different element than the proposed method,
            sum over elements of max(C2_k - proposed_k, 0); equal to the
            strokes taken away, since the totals are the same

Writes outputs/review_c2c3/allocation/allocation_n{n}.csv (one row per image)
and allocation_n{n}.txt (summary).

Usage: python tools/compare_c2_allocation.py --n 16 [--c2-runs DIR]
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
OUT = ROOT / "outputs/review_c2c3/allocation"
C2_RUNS = {16: ROOT / "outputs/review_c2c3/runs/C2_n16_s0",
           32: ROOT / "outputs/review_c2c3/c2_n32/runs/C2_n32_s0"}


def allocation(run_dir):
    """{element: initial strokes}, outline included, in the run's element order."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if "effective_parts" in meta:
        return {p["name"]: int(p["n_strokes"]) for p in meta["effective_parts"]}, "effective_parts"
    counts = collections.Counter()
    with (run_dir / "semantic_stroke_analysis.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["step"] == "0":
                counts[row["assigned_part_name"]] += 1
    names = ["outline"] + [p["name"] for p in meta["sam_retained_parts"]]
    return {name: counts.get(name, 0) for name in names}, "stroke_analysis_step0"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--c2-runs", default=None)
    args = parser.parse_args(argv)
    c2_root = Path(args.c2_runs) if args.c2_runs else C2_RUNS[args.n]
    inputs = ANALYSIS / f"v2_d0b_s0_eval_inputs/D0b_n{args.n}_s0.csv"
    with inputs.open(newline="", encoding="utf-8") as f:
        proposed_runs = {r["sample_id"]: Path(r["sketch_image"]).parent for r in csv.DictReader(f)}

    rows, moved_by_element = [], collections.Counter()
    for sample, run in sorted(proposed_runs.items()):
        cls = sample.rsplit("_", 1)[0]
        c2_dirs = sorted((c2_root / cls / sample).glob("*/meta.json"))
        if not c2_dirs:
            raise SystemExit(f"no C2 run for {sample} under {c2_root}")
        prop, source = allocation(run)
        c2, _ = allocation(c2_dirs[0].parent)
        if set(prop) != set(c2):
            raise SystemExit(f"{sample}: element sets differ {sorted(prop)} / {sorted(c2)}")
        if sum(prop.values()) != args.n or sum(c2.values()) != args.n:
            raise SystemExit(f"{sample}: totals {sum(prop.values())} / {sum(c2.values())}")
        elements = [name for name in c2 if name != "outline"]
        moved = sum(max(c2[e] - prop[e], 0) for e in elements)
        for e in elements:
            moved_by_element[(cls, e)] += c2[e] - prop[e]
        rows.append({
            "image": sample, "class": cls, "proposed_source": source,
            "K": len(elements), "outline_proposed": prop["outline"], "outline_C2": c2["outline"],
            "differs": moved > 0, "moved": moved,
            "drawn_proposed": sum(prop[e] > 0 for e in elements),
            "drawn_C2": sum(c2[e] > 0 for e in elements),
            "gained": "|".join(f"{e}+{c2[e] - prop[e]}" for e in elements if c2[e] > prop[e]),
            "lost": "|".join(f"{e}{c2[e] - prop[e]}" for e in elements if c2[e] < prop[e]),
            "proposed": "|".join(f"{e}:{prop[e]}" for e in elements),
            "C2": "|".join(f"{e}:{c2[e]}" for e in elements),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"allocation_n{args.n}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    differ = [r for r in rows if r["differs"]]
    element_strokes = args.n - rows[0]["outline_proposed"]
    hist = collections.Counter(r["moved"] for r in rows)
    lines = [
        f"n = {args.n}: {len(rows)} images, outline strokes "
        f"{sorted({r['outline_proposed'] for r in rows})} (proposed) / "
        f"{sorted({r['outline_C2'] for r in rows})} (C2), element strokes {element_strokes}",
        f"proposed allocation read from: {dict(collections.Counter(r['proposed_source'] for r in rows))}",
        f"images whose element allocation differs: {len(differ)} / {len(rows)}",
        f"strokes moved to another element per image: mean {sum(r['moved'] for r in rows) / len(rows):.2f} "
        f"over all images, {sum(r['moved'] for r in differ) / max(len(differ), 1):.2f} over the differing ones, "
        f"max {max(r['moved'] for r in rows)}, total {sum(r['moved'] for r in rows)} "
        f"of {element_strokes * len(rows)} element strokes",
        "histogram of moved: " + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)),
        f"elements given at least one stroke, mean: proposed "
        f"{sum(r['drawn_proposed'] for r in rows) / len(rows):.2f}, C2 "
        f"{sum(r['drawn_C2'] for r in rows) / len(rows):.2f} (K mean {sum(r['K'] for r in rows) / len(rows):.2f})",
        "",
        "net change per element, summed over the images of a class (C2 - proposed, nonzero only):",
    ]
    by_class = collections.defaultdict(list)
    for (cls, e), d in sorted(moved_by_element.items()):
        if d:
            by_class[cls].append(f"{e}{d:+d}")
    lines += [f"  {cls:9s} {' '.join(v)}" for cls, v in sorted(by_class.items())]
    text = "\n".join(lines)
    (OUT / f"allocation_n{args.n}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
