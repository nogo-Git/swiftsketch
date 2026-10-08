"""beta 0.15-1.00 at n = 16/24/32, seed 0: 50-image mean and se50 per metric.

Reads only existing outputs (runs nothing):
    F4, P4, R4    <prefix>_edge_prf.csv at sigma 4
    Recognition   <prefix>_eval/<tag>_scores.csv
    DreamSIM, MS-SSIM   the perceptual JSON of each condition
plus each run's meta.json for the strokes given to the outline and to the
elements at initialization (effective_parts).

    beta 0.50       the composite D0b v2 seed-0 set (v2_d0b_s0)
    beta 0.15-0.35  phases 5-7 (output_v2_d0b)
    beta 0.65-1.00  phase 13 (output_v2_betahi)
    CS              ControlSketch (K-Means, no geometry loss) seed 0, for reference

se50 = SD over the 50 images / sqrt(50).

Writes outputs/analysis/beta_extended/{summary.csv, summary.txt, allocation.csv,
per_image.csv}.

Usage: python tools/summarize_beta_extended.py
"""

import ast
import csv
import json
import statistics as st
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "outputs/analysis"
OUT_DIR = ANALYSIS / "beta_extended"
NS = (16, 24, 32)
BETAS = ("0.15", "0.25", "0.35", "0.50", "0.65", "0.80", "1.00")
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSIM", "MS-SSIM")
PHASE = {("0.35", 16): 5, ("0.35", 24): 6, ("0.35", 32): 6, ("0.25", 24): 6,
         ("0.25", 32): 6, ("0.25", 16): 7, ("0.15", 16): 7, ("0.15", 24): 7,
         ("0.15", 32): 7}


def sources(label, n):
    """(eval prefix, tag, perceptual JSON) of one condition."""
    if label == "CS":
        tag = f"KM_n{n}_s0"
        return "v2_kmeans_p4", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    if label == "0.50":
        tag = f"D0b_n{n}_s0"
        return "v2_d0b_s0", tag, ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json"
    tag = f"D0b_b{label.replace('.', '')}_n{n}_s0"
    if (label, n) in PHASE:
        return (f"v2_d0b_p{PHASE[(label, n)]}", f"D0b_b0{label[2:]}_n{n}_s0",
                ANALYSIS / f"beta_grid_perceptual/D0b_b0{label[2:]}_n{n}_s0.json")
    return "v2_betahi_p13", tag, OUT_DIR / f"perceptual/{tag}.json"


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load(label, n):
    """{sample_id: {metric: value, 'sketch': path}}, or None if not evaluated yet."""
    prefix, tag, perceptual = sources(label, n)
    scores = ANALYSIS / f"{prefix}_eval/{tag}_scores.csv"
    prf = ANALYSIS / f"{prefix}_edge_prf.csv"
    if not (scores.is_file() and prf.is_file() and perceptual.is_file()):
        return None
    out = {r["sample_id"]: {"sketch": r["sketch_image"],
                            "Recognition": float(r["recognition_score"])}
           for r in rows_of(scores)}
    for r in rows_of(prf):
        if r["condition"] == tag and float(r["sigma"]) == 4.0:
            out[r["sample_id"]].update(F4=float(r["f_score"]), P4=float(r["precision"]),
                                       R4=float(r["recall"]))
    for r in json.loads(perceptual.read_text(encoding="utf-8"))["results"]:
        item = out[r["sample_id"]]
        if r["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {r['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def allocation(sketch):
    """(outline strokes, element strokes, elements with >= 1 stroke) from meta.json."""
    run = Path(sketch).parent
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if "effective_parts" not in meta:
        # stage-1 runs (31 images of the beta 0.50 set) predate effective_parts:
        # count the step-0 strokes; elements in the reference are not recorded.
        counts = {}
        for r in rows_of(run / "semantic_stroke_analysis.csv"):
            if r["step"] == "0":
                counts[r["assigned_part_name"]] = counts.get(r["assigned_part_name"], 0) + 1
        outline = counts.pop("outline", 0)
        return outline, sum(counts.values()), len(counts), None
    parts = meta["effective_parts"]
    parts = parts if isinstance(parts, list) else ast.literal_eval(parts)
    outline = sum(p["n_strokes"] for p in parts if p["name"] == "outline")
    elements = [p for p in parts if p["name"] != "outline"]
    return (outline, sum(p["n_strokes"] for p in elements),
            sum(1 for p in elements if p["n_strokes"] > 0),
            sum(1 for p in elements if p["in_reference"]))


def stats(values):
    return st.mean(values), st.stdev(values) / len(values) ** 0.5


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, per_image, alloc_rows, lines = [], [], [], []
    for n in NS:
        lines.append(f"\n## n = {n}   (mean ± se50 over 50 images)")
        lines.append(f"{'beta':>5s} {'n0':>5s} {'n_el':>5s} " +
                     " ".join(f"{m:>15s}" for m in METRICS))
        for label in ("CS",) + BETAS:
            data = load(label, n)
            if data is None:
                lines.append(f"{label:>5s}  -- not evaluated yet")
                continue
            n0 = n_el = ""
            if label != "CS":
                allocs = [allocation(v["sketch"]) for v in data.values()]
                outline = sorted({a[0] for a in allocs})
                element = sorted({a[1] for a in allocs})
                n0, n_el = "/".join(map(str, outline)), "/".join(map(str, element))
                alloc_rows.append({
                    "beta": label, "n": n, "outline_strokes": n0, "element_strokes": n_el,
                    "images_with_other_split": sum(a[0] != allocs[0][0] for a in allocs),
                    "elements_with_strokes_mean": round(st.mean(a[2] for a in allocs), 3),
                    "elements_in_reference_mean": round(
                        st.mean(a[3] for a in allocs if a[3] is not None), 3),
                    "images_with_elements_in_reference": sum(
                        a[3] > 0 for a in allocs if a[3] is not None),
                    "images_without_reference_record": sum(a[3] is None for a in allocs),
                })
            row = {"beta": label, "n": n, "outline_strokes": n0, "element_strokes": n_el}
            cells = []
            for m in METRICS:
                mean, se = stats([v[m] for v in data.values()])
                row[m], row[f"{m}_se50"] = round(mean, 4), round(se, 4)
                cells.append(f"{mean:.3f}±{se:.3f}")
            summary.append(row)
            lines.append(f"{label:>5s} {n0:>5s} {n_el:>5s} " +
                         " ".join(f"{c:>15s}" for c in cells))
            for sample, values in data.items():
                per_image.append({"beta": label, "n": n, "image": sample,
                                  **{m: values[m] for m in METRICS}})
    for name, rows in (("summary", summary), ("per_image", per_image),
                       ("allocation", alloc_rows)):
        if rows:
            with (OUT_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
