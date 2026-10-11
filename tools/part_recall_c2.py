"""Per-element contour recall of C2 (uniform weights) against the proposed method.

For every image, seed 0, n = 16 and n = 32, four conditions are scored on the
same reference: the proposed method (v2_d0b_s0), C2, ControlSketch (v2_kmeans_p4)
and + geometry loss (v2_kmgeo_p2). No sketch is regenerated.

    element contour of k   the boundary of k's SAM3 mask (the masks every run of
                           the proposed method uses, read from the C2 run's
                           semantic cache and mapped to the original frame as in
                           make_review_c2c3_figure.py), minus every pixel within
                           4 px of the object outline (foreground boundary of the
                           SDXL mask)
    R_k                    share of those contour pixels within 4 px of the
                           thinned sketch (the sketch as measure_edge_prf.py reads
                           it)
    R_out                  the same for the object outline

An element whose contour keeps fewer than MIN_PX pixels is left out (its recall
is mostly noise). Weights w_k are the proposed method's (effective_parts of the
C3 run, the same initialization and element set; checked against the proposed
run where it records them).

    1. top3 / rest   per image the mean R_k over the three heaviest elements and
                     over the others (elements kept after MIN_PX; ties broken by
                     the run's element order)
    2. lost / gained per image the mean R_k over the elements C2 gives fewer /
                     more strokes than the proposed method (allocation_n{n}.csv)
    3. weighted      sum_k w_k R_k, weights renormalized over the elements kept

Per group: mean over the images that have it, paired difference proposed - X
(mean +- SE) and the two-sided Wilcoxon signed-rank p.

Writes outputs/review_c2c3/part_recall/{per_element.csv, per_image.csv,
summary.csv, summary.txt}.

Usage: python tools/part_recall_c2.py
"""

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
REVIEW = ROOT / "outputs/review_c2c3"
OUT = REVIEW / "part_recall"
SAMPLES = ROOT / "SDXL_samples"
SIGMA = 4.0
MIN_PX = 30
CONDS = ("proposed", "C2", "CS", "geo")
C3_RUNS = REVIEW / "runs/C3_n16_s0"
C2_RUNS = {16: REVIEW / "runs/C2_n16_s0", 32: REVIEW / "c2_n32/runs/C2_n32_s0"}


def inputs(cond, n):
    return {
        "proposed": ANALYSIS / f"v2_d0b_s0_eval_inputs/D0b_n{n}_s0.csv",
        "C2": (REVIEW / "analysis/C2_eval_inputs/C2_n16_s0.csv" if n == 16
               else REVIEW / "c2_n32/analysis/C2_eval_inputs/C2_n32_s0.csv"),
        "CS": ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s0.csv",
        "geo": ANALYSIS / f"v2_kmgeo_p2_eval_inputs/KMgeo_n{n}_s0.csv",
    }[cond]


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def run_dir(root, cls, sample):
    found = glob.glob(str(root / cls / sample / "*/meta.json"))
    if len(found) != 1:
        raise SystemExit(f"{root}/{cls}/{sample}: {len(found)} runs")
    return Path(found[0]).parent


def proposed_weights(cls, sample):
    meta = json.loads((run_dir(C3_RUNS, cls, sample) / "meta.json").read_text(encoding="utf-8"))
    return {p["name"]: float(p["weight"]) for p in meta["effective_parts"] if p["name"] != "outline"}


def reference(n, cls, sample):
    """Ordered {element: contour}, the outline, from the C2 run of this n."""
    run = run_dir(C2_RUNS[n], cls, sample)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run / "config.npy", allow_pickle=True).item()
    masks = np.load(run.parents[3] / "_semantic_cache" / meta["cache_hash"]
                    / f"masks_{meta['segmentation_key']}.npz")
    names = list(masks["names"])
    fg = np.load(SAMPLES / cls / f"{sample}.npz", allow_pickle=True)["mask"] > 0
    outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
    near_outline = distance_transform_edt(~outline) <= SIGMA
    contours = {}
    for part in meta["effective_parts"]:
        if part["name"] == "outline":
            continue
        if names.count(part["name"]) != 1:
            raise SystemExit(f"{sample}: mask '{part['name']}' found {names.count(part['name'])} times")
        mask = to_original(masks[f"mask_{names.index(part['name']):04d}"], config)
        edge = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
        contours[part["name"]] = edge & ~near_outline
    return contours, outline


def recall(target, near_ink):
    return float((target & near_ink).sum() / target.sum())


def paired(a, b):
    """Mean and SE of a - b over the shared images, Wilcoxon p, count."""
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    p = wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5, p, len(diffs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    per_element, per_image, summary, lines = [], [], [], []
    for n in (16, 32):
        entries = {c: {r["sample_id"]: r for r in rows_of(inputs(c, n))} for c in CONDS}
        allocation = {r["image"]: r for r in rows_of(REVIEW / f"allocation/allocation_n{n}.csv")}
        samples = sorted(entries["proposed"])
        assert all(sorted(entries[c]) == samples for c in CONDS) and len(samples) == 50
        groups = {c: {g: {} for g in ("outline", "top3", "rest", "lost", "gained", "weighted")}
                  for c in CONDS}
        skipped = 0
        for sample in samples:
            cls = entries["proposed"][sample]["class_name"]
            weights = proposed_weights(cls, sample)
            contours, outline = reference(n, cls, sample)
            if list(contours) != list(weights):
                raise SystemExit(f"{sample}: element sets differ")
            prop_meta = json.loads((Path(entries["proposed"][sample]["sketch_image"]).parent
                                    / "meta.json").read_text(encoding="utf-8"))
            for p in prop_meta.get("effective_parts", []):
                if p["name"] != "outline" and abs(p["weight"] - weights[p["name"]]) > 1e-9:
                    raise SystemExit(f"{sample}: weight of {p['name']} differs from the proposed run")
            kept = [k for k in contours if contours[k].sum() >= MIN_PX]
            skipped += len(contours) - len(kept)
            ranked = sorted(kept, key=lambda k: (-weights[k], list(contours).index(k)))
            alloc = allocation[sample]
            prop_n = dict(kv.split(":") for kv in alloc["proposed"].split("|"))
            c2_n = dict(kv.split(":") for kv in alloc["C2"].split("|"))
            lost = [k for k in kept if int(c2_n[k]) < int(prop_n[k])]
            gained = [k for k in kept if int(c2_n[k]) > int(prop_n[k])]
            w_kept = sum(weights[k] for k in kept)
            for cond in CONDS:
                ink = load_ink(Path(entries[cond][sample]["sketch_image"]), INK_THRESHOLD, True)
                near_ink = distance_transform_edt(~ink) <= SIGMA
                if near_ink.shape != outline.shape:
                    raise SystemExit(f"{cond} {sample}: sketch {near_ink.shape} vs mask {outline.shape}")
                r = {k: recall(contours[k], near_ink) for k in kept}
                g = groups[cond]
                g["outline"][sample] = recall(outline, near_ink)
                if ranked[:3]:
                    g["top3"][sample] = st.mean(r[k] for k in ranked[:3])
                if ranked[3:]:
                    g["rest"][sample] = st.mean(r[k] for k in ranked[3:])
                if lost:
                    g["lost"][sample] = st.mean(r[k] for k in lost)
                if gained:
                    g["gained"][sample] = st.mean(r[k] for k in gained)
                if w_kept > 0:
                    g["weighted"][sample] = sum(weights[k] * r[k] for k in kept) / w_kept
                for k in kept:
                    per_element.append({
                        "n": n, "cond": cond, "image": sample, "class": cls, "element": k,
                        "weight": weights[k], "rank": ranked.index(k) + 1,
                        "strokes_proposed": int(prop_n[k]), "strokes_C2": int(c2_n[k]),
                        "contour_px": int(contours[k].sum()), "recall": round(r[k], 4)})
                per_image.append({"n": n, "cond": cond, "image": sample,
                                  **{name: (round(v[sample], 4) if sample in v else "")
                                     for name, v in g.items()}})

        lines.append(f"n = {n}, seed 0, 50 images; elements kept {sum(1 for e in per_element if e['n'] == n and e['cond'] == 'proposed')}, "
                     f"left out (< {MIN_PX} contour px) {skipped}")
        lines.append(f"{'group':>9s} {'images':>6s} " + " ".join(f"{c:>9s}" for c in CONDS)
                     + "   proposed - C2 (p)       proposed - CS (p)       proposed - geo (p)")
        for name in ("top3", "rest", "lost", "gained", "weighted", "outline"):
            means = {c: st.mean(groups[c][name].values()) for c in CONDS}
            row = {"n": n, "group": name, "images": len(groups["proposed"][name]),
                   **{c: round(means[c], 4) for c in CONDS}}
            text = f"{name:>9s} {row['images']:6d} " + " ".join(f"{means[c]:9.3f}" for c in CONDS)
            for other in ("C2", "CS", "geo"):
                d, se, p, _ = paired(groups["proposed"][name], groups[other][name])
                row.update({f"d_{other}": round(d, 4), f"se_{other}": round(se, 4), f"p_{other}": f"{p:.2g}"})
                text += f"   {d:+.3f} ± {se:.3f} ({p:.2g})"
            lines.append(text)
            summary.append(row)
        lines.append("")

    lines.append("top3/rest: the three heaviest elements by the proposed weight and the others; "
                 "lost/gained: elements C2 gives fewer/more strokes; weighted: sum w_k R_k / sum w_k; "
                 "differences are proposed - X, mean ± SE over the images that have the group, "
                 "Wilcoxon signed-rank p")
    for name, rows in (("per_element", per_element), ("per_image", per_image), ("summary", summary)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
