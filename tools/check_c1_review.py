"""Review C1: F4 against Recognition, per-element recall over 3 seeds, and E against TEED.

Post-processing only; no sketch is regenerated. Writes under outputs/analysis/check_c1/:

1. f4_recognition.{pdf,png,csv}
   One point per (condition, n): table 2 (ControlSketch, + geometry, proposed;
   3-seed mean, outputs/analysis/three_seeds/per_image.csv), table 3 (proposed,
   no SDS, position term only, coverage term only; seed 0,
   outputs/analysis/geo_ablation/per_image.csv) and C2 / C3 (seed 0,
   outputs/review_c2c3). Colour = n, marker = condition.

2. part_recall.{csv,txt}, part_recall_per_image.csv
   The definitions of tools/part_recall_c2.py (element contour = boundary of its
   SAM3 mask minus every pixel within 4 px of the object outline; recall = share
   within 4 px of the thinned sketch; elements under 30 contour px left out;
   weighted = sum w_k R_k / sum w_k with the proposed weights), for ControlSketch,
   + geometry and the proposed method, n = 16/24/32, seeds 0-2. The masks, the
   frame mapping and the weights are taken as in part_recall_c2.py, from the
   C2 n = 16 and C3 runs; the n = 32 contours are checked against the C2 n = 32
   runs that part_recall_c2.py used. Per image the 3 seeds are averaged first;
   differences proposed - X are over the 50 images, with the Wilcoxon p.

3. e_teed_overlap.{csv,txt}
   E = the edge_mask of the geometry-loss reference of the proposed runs (the
   boundaries of the outline and element regions; semantic cache,
   reference_<key>.npz), mapped to the original frame like the element masks.
   T = TEED reference edges as measure_edge_prf.py builds them (threshold 0.25).
   Per image: share of E within 4 px of T, and share of T within 4 px of E.
"""

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import binary_erosion, distance_transform_edt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import part_recall_c2 as pr  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import DEFAULT_TEED, EDGE_THRESHOLD, INK_THRESHOLD, load_ink, load_reference  # noqa: E402

ANALYSIS = ROOT / "outputs/analysis"
REVIEW = ROOT / "outputs/review_c2c3"
OUT = ANALYSIS / "check_c1"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
SIGMA = 4.0
MIN_PX = pr.MIN_PX
D0B_RUNS = ROOT / "ControlSketch/output_v2_d0b"


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- 1. scatter

POINT_STYLE = {   # label: (marker, filled, legend text)
    "CS": ("o", True, "ControlSketch"),
    "CS+geo": ("s", True, "+ geometry"),
    "Proposed": ("*", True, "Proposed (3 seeds)"),
    "Proposed s0": ("*", False, "Proposed (seed 0)"),
    "NoSDS": ("v", False, "w/o SDS"),
    "PosOnly": ("<", False, "position term only"),
    "CovOnly": (">", False, "coverage term only"),
    "C2": ("D", False, "C2 uniform weights"),
    "C3": ("P", False, "C3 init only"),
}
N_COLOURS = {16: "#1b6ca8", 24: "#e08a1e", 32: "#2a9d55"}


def scatter_points():
    points = []
    def add(label, n, source, rows):
        f4 = [float(r["F4"]) for r in rows]
        rec = [float(r["Recognition"]) for r in rows]
        if len(rows) != 50:
            raise SystemExit(f"{label} n={n}: {len(rows)} images")
        points.append({"condition": label, "n": n, "source": source, "images": len(rows),
                       "F4": st.mean(f4), "Recognition": st.mean(rec)})

    table2 = rows_of(ANALYSIS / "three_seeds/per_image.csv")
    for n in NS:
        for cond, label in (("CS", "CS"), ("CS+geo", "CS+geo"), ("D0b", "Proposed")):
            add(label, n, "table 2, seeds 0-2", [r for r in table2 if r["table"] == "table2"
                                               and int(r["n"]) == n and r["condition"] == cond])
    table3 = rows_of(ANALYSIS / "geo_ablation/per_image.csv")
    for n in NS:
        for cond, label in (("D0b", "Proposed s0"), ("A", "NoSDS"), ("B", "PosOnly"),
                            ("C", "CovOnly")):
            add(label, n, "table 3, seed 0",
                [r for r in table3 if int(r["n"]) == n and r["condition"] == cond])
    review16 = rows_of(REVIEW / "analysis/per_image.csv")
    add("C2", 16, "review C2, seed 0", [r for r in review16 if r["cond"] == "C2"])
    add("C3", 16, "review C3, seed 0", [r for r in review16 if r["cond"] == "C3"])
    review32 = rows_of(REVIEW / "c2_n32/analysis/per_image.csv")
    add("C2", 32, "review C2, seed 0", [r for r in review32 if r["cond"] == "C2"])
    return points


def plot_scatter(points):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8 / 2.54, 6.4 / 2.54))
    for p in points:
        marker, filled, _ = POINT_STYLE[p["condition"]]
        colour = N_COLOURS[p["n"]]
        size = 42 if marker == "*" else 18
        ax.scatter(p["F4"], p["Recognition"], s=size, marker=marker, linewidths=0.7,
                   facecolors=colour if filled else "white", edgecolors=colour, zorder=3)
    ax.set_xlabel("F4")
    ax.set_ylabel("Recognition")
    ax.grid(True, linewidth=0.3, color="#dddddd", zorder=0)
    cond_handles = [plt.Line2D([], [], linestyle="none", marker=m, markersize=6 if m == "*" else 4,
                               markerfacecolor="#555555" if f else "white",
                               markeredgecolor="#555555", markeredgewidth=0.7, label=t)
                    for m, f, t in POINT_STYLE.values()]
    n_handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=4, color=c,
                            label=f"n = {n}") for n, c in N_COLOURS.items()]
    first = ax.legend(handles=cond_handles, loc="upper left", fontsize=5, frameon=False,
                      handletextpad=0.2, borderaxespad=0.3, labelspacing=0.25)
    ax.add_artist(first)
    ax.legend(handles=n_handles, loc="lower right", fontsize=5, frameon=False,
              handletextpad=0.2, borderaxespad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"f4_recognition.{suffix}", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------- 2. part recall

def part_inputs(cond, n, seed):
    if cond == "CS":
        return ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s{seed}.csv"
    if cond == "geo":
        prefix = "v2_kmgeo_p2" if seed == 0 else "v2_kmgeo_p10"
        return ANALYSIS / f"{prefix}_eval_inputs/KMgeo_n{n}_s{seed}.csv"
    prefix = "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
    return ANALYSIS / f"{prefix}_eval_inputs/D0b_n{n}_s{seed}.csv"


def check_proposed_weights(sketch_png, weights, sample):
    meta = json.loads((Path(sketch_png).parent / "meta.json").read_text(encoding="utf-8"))
    for p in meta.get("effective_parts", []):
        if p["name"] != "outline" and abs(p["weight"] - weights[p["name"]]) > 1e-9:
            raise SystemExit(f"{sample}: weight of {p['name']} differs in {sketch_png}")


def part_recall():
    conds = ("proposed", "CS", "geo")
    entries = {(c, n, s): {r["sample_id"]: r for r in rows_of(part_inputs(c, n, s))}
               for c in conds for n in NS for s in SEEDS}
    samples = sorted(entries[("proposed", 16, 0)])
    if len(samples) != 50 or any(sorted(v) != samples for v in entries.values()):
        raise SystemExit("run sets do not share the same 50 images")

    per_image, n32_checked, skipped, kept_total = [], 0, 0, 0
    values = {}   # (cond, n, group) -> {sample: seed-averaged value}
    for sample in samples:
        cls = entries[("proposed", 16, 0)][sample]["class_name"]
        weights = pr.proposed_weights(cls, sample)
        contours, outline = pr.reference(16, cls, sample)
        contours32, outline32 = pr.reference(32, cls, sample)
        if list(contours) != list(weights) or list(contours32) != list(contours) \
                or not np.array_equal(outline, outline32) \
                or any(not np.array_equal(contours[k], contours32[k]) for k in contours):
            raise SystemExit(f"{sample}: element contours differ between the C2 n=16 and n=32 runs")
        n32_checked += 1
        kept = [k for k in contours if contours[k].sum() >= MIN_PX]
        skipped += len(contours) - len(kept)
        kept_total += len(kept)
        w_kept = sum(weights[k] for k in kept)
        for n in NS:
            for cond in conds:
                seed_vals = {"weighted": [], "outline": []}
                for seed in SEEDS:
                    sketch_png = entries[(cond, n, seed)][sample]["sketch_image"]
                    if cond == "proposed":
                        check_proposed_weights(sketch_png, weights, sample)
                    ink = load_ink(Path(sketch_png), INK_THRESHOLD, True)
                    near_ink = distance_transform_edt(~ink) <= SIGMA
                    r = {k: pr.recall(contours[k], near_ink) for k in kept}
                    weighted = sum(weights[k] * r[k] for k in kept) / w_kept if w_kept > 0 else None
                    out_r = pr.recall(outline, near_ink)
                    per_image.append({"n": n, "cond": cond, "seed": seed, "image": sample,
                                      "class": cls, "elements_kept": len(kept),
                                      "weighted": "" if weighted is None else round(weighted, 6),
                                      "outline": round(out_r, 6), "sketch": sketch_png})
                    if weighted is not None:
                        seed_vals["weighted"].append(weighted)
                    seed_vals["outline"].append(out_r)
                for group, vals in seed_vals.items():
                    if len(vals) == len(SEEDS):
                        values.setdefault((cond, n, group), {})[sample] = st.mean(vals)
        print(f"part recall {sample}", flush=True)

    summary, lines = [], [
        f"elements kept {kept_total}, left out (< {MIN_PX} contour px) {skipped}; "
        f"contours identical between the C2 n=16 and n=32 runs for {n32_checked}/50 images",
        "values: per image the 3 seeds averaged, then the mean over the images;",
        "differences: proposed - X over the same images, mean ± SE, two-sided Wilcoxon signed-rank p",
        ""]
    for n in NS:
        lines.append(f"## n = {n}, seeds 0-2")
        lines.append(f"{'group':>9s} {'images':>6s} {'proposed':>9s} {'CS':>9s} {'geo':>9s}"
                     f"   {'proposed - CS (p)':>24s}   {'proposed - geo (p)':>24s}")
        for group in ("weighted", "outline"):
            means = {c: st.mean(values[(c, n, group)].values()) for c in conds}
            row = {"n": n, "group": group, "images": len(values[("proposed", n, group)]),
                   **{c: means[c] for c in conds}}
            text = f"{group:>9s} {row['images']:6d} " + " ".join(f"{means[c]:9.4f}" for c in conds)
            for other in ("CS", "geo"):
                a, b = values[("proposed", n, group)], values[(other, n, group)]
                keys = sorted(set(a) & set(b))
                diffs = [a[k] - b[k] for k in keys]
                p = wilcoxon(diffs).pvalue
                se = st.stdev(diffs) / len(diffs) ** 0.5
                row.update({f"d_{other}": st.mean(diffs), f"se_{other}": se, f"p_{other}": p,
                            f"images_proposed_higher_{other}": sum(d > 0 for d in diffs)})
                text += f"   {st.mean(diffs):+.4f} ± {se:.4f} ({p:.2g})"
            lines.append(text)
            summary.append(row)
        lines.append("")
    lines.append("weighted: element contour recall weighted by the proposed weights; "
                 "outline: recall of the object outline; geo = ControlSketch + geometry loss")
    write_csv(OUT / "part_recall_per_image.csv", per_image)
    write_csv(OUT / "part_recall.csv", summary)
    text = "\n".join(lines)
    (OUT / "part_recall.txt").write_text(text + "\n", encoding="utf-8")
    return text


# --------------------------------------------------------- 3. E against TEED

def proposed_reference(cls, sample):
    """E in the original frame, and the reference key, from the D0b v2 runs (n, seeds 1-2)."""
    found = {}
    for n in NS:
        for seed in (1, 2):
            pattern = str(D0B_RUNS / f"D0b_n{n}_s{seed}" / cls / sample / "*/meta.json")
            metas = glob.glob(pattern)
            if len(metas) != 1:
                raise SystemExit(f"{pattern}: {len(metas)} runs")
            meta = json.loads(Path(metas[0]).read_text(encoding="utf-8"))
            found[(n, seed)] = (meta["cache_hash"], meta["reference_key"], Path(metas[0]).parent)
    keys = {v[:2] for v in found.values()}
    if len(keys) != 1:
        raise SystemExit(f"{sample}: reference differs between runs {keys}")
    cache_hash, reference_key = keys.pop()
    archive = np.load(D0B_RUNS / "_semantic_cache" / cache_hash / f"reference_{reference_key}.npz")
    edge = archive["edge_mask"].astype(bool)
    frames = [to_original(edge, np.load(run / "config.npy", allow_pickle=True).item())
              for _, _, run in found.values()]
    if any(not np.array_equal(frames[0], f) for f in frames[1:]):
        raise SystemExit(f"{sample}: E maps differently between runs")
    return frames[0], reference_key, int(edge.sum())


def e_teed_overlap():
    rows = []
    samples = rows_of(part_inputs("proposed", 16, 1))
    for entry in sorted(samples, key=lambda r: r["sample_id"]):
        cls, sample = entry["class_name"], entry["sample_id"]
        e_map, reference_key, e_px_opt = proposed_reference(cls, sample)
        teed = load_reference(DEFAULT_TEED, cls, sample, e_map.shape, EDGE_THRESHOLD)
        near_teed = distance_transform_edt(~teed) <= SIGMA
        near_e = distance_transform_edt(~e_map) <= SIGMA
        rows.append({"class": cls, "image": sample, "reference_key": reference_key,
                     "E_px_opt_frame": e_px_opt, "E_px": int(e_map.sum()), "TEED_px": int(teed.sum()),
                     "E_near_TEED": float((e_map & near_teed).sum() / e_map.sum()),
                     "TEED_near_E": float((teed & near_e).sum() / teed.sum())})
    lines = [f"E: edge_mask of the proposed runs' geometry reference (same key in every n, seeds 1-2), "
             f"original frame; TEED: threshold {EDGE_THRESHOLD}; tolerance {SIGMA:g} px; {len(rows)} images",
             f"{'':28s} {'mean':>7s} {'min':>7s} {'max':>7s} {'median':>7s}"]
    for key, label in (("E_near_TEED", "share of E within 4 px of TEED"),
                       ("TEED_near_E", "share of TEED within 4 px of E")):
        v = [r[key] for r in rows]
        lo, hi = min(rows, key=lambda r: r[key]), max(rows, key=lambda r: r[key])
        lines.append(f"{label:28s} {st.mean(v):7.4f} {min(v):7.4f} {max(v):7.4f} {st.median(v):7.4f}"
                     f"   (min {lo['image']}, max {hi['image']})")
    for key in ("E_px", "TEED_px"):
        v = [r[key] for r in rows]
        lines.append(f"{key:28s} {st.mean(v):7.0f} {min(v):7d} {max(v):7d}")
    lines.append("\nper class (mean of E_near_TEED / TEED_near_E):")
    for cls in sorted({r["class"] for r in rows}):
        sub = [r for r in rows if r["class"] == cls]
        lines.append(f"  {cls:10s} {st.mean(r['E_near_TEED'] for r in sub):.3f} / "
                     f"{st.mean(r['TEED_near_E'] for r in sub):.3f}  ({len(sub)} images)")
    write_csv(OUT / "e_teed_overlap.csv", rows)
    text = "\n".join(lines)
    (OUT / "e_teed_overlap.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = scatter_points()
    write_csv(OUT / "f4_recognition.csv", points)
    plot_scatter(points)
    for p in points:
        print(f"{p['condition']:12s} n={p['n']}  F4 {p['F4']:.4f}  Recognition {p['Recognition']:.4f}"
              f"  ({p['source']})")
    print(e_teed_overlap())
    print(part_recall())
    return 0


if __name__ == "__main__":
    sys.exit(main())
