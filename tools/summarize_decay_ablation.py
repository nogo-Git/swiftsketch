"""lambda(r) decay ablation: each condition next to the proposed method (D0b v2).

    base       r_h = r_d = 0.2, the proposed method, seed 0 (the composite set
               v2_d0b_s0 of Table 3; not rerun)
    NoDecay    r_h = 1.0 (lambda = 1 throughout)
    FastDecay  r_h = 0.2, r_d = 0.1
    SlowDecay  r_h = 0.2, r_d = 0.4

Metrics as in Table 3 - F4, P4, R4 (edge P/R/F at sigma 4), Recognition,
DreamSIM, MS-SSIM - plus skel_px, the pixel count of the thinned sketch (the
denominator of P4). Mean over the 50 images and the paired difference to base,
mean +- se50 (SD of the per-image differences / sqrt(50)). Conditions not yet
evaluated are left out.

Writes outputs/ablation_decay/analysis/{summary.csv, summary.txt, per_image.csv}.

Usage: python tools/summarize_decay_ablation.py
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
OUT = ROOT / "outputs/ablation_decay/analysis"
NS = (16, 24, 32)
CONDS = ("base", "NoDecay", "FastDecay", "SlowDecay")
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSIM", "MS-SSIM", "skel_px")


def sources(cond, n):
    """(scores CSV, edge P/R/F CSV, perceptual JSON, tag)."""
    if cond == "base":
        tag = f"D0b_n{n}_s0"
        return (ANALYSIS / f"v2_d0b_s0_eval/{tag}_scores.csv",
                ANALYSIS / "v2_d0b_s0_edge_prf.csv",
                ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json", tag)
    tag = f"{cond}_n{n}_s0"
    return (OUT / f"{cond}_eval/{tag}_scores.csv", OUT / f"{cond}_edge_prf.csv",
            OUT / f"perceptual/{tag}.json", tag)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load(cond, n):
    """{sample_id: {metric: value}}, or None if not evaluated yet."""
    scores, prf, perceptual, tag = sources(cond, n)
    if not (scores.is_file() and prf.is_file() and perceptual.is_file()):
        return None
    out = {r["sample_id"]: {"sketch": r["sketch_image"],
                            "Recognition": float(r["recognition_score"])}
           for r in rows_of(scores)}
    for r in rows_of(prf):
        if r["condition"] == tag and float(r["sigma"]) == 4.0:
            out[r["sample_id"]].update(F4=float(r["f_score"]), P4=float(r["precision"]),
                                       R4=float(r["recall"]), skel_px=int(r["n_sketch_px"]))
    for r in json.loads(perceptual.read_text(encoding="utf-8"))["results"]:
        item = out[r["sample_id"]]
        if r["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {r['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def mean_se(values):
    return st.mean(values), st.stdev(values) / len(values) ** 0.5


def fmt(metric, value):
    return f"{value:.0f}" if metric == "skel_px" else f"{value:.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, per_image, lines = [], [], []
    for n in NS:
        base = load("base", n)
        lines.append(f"\n## n = {n}   mean over 50 images; [paired difference to base ± se50]")
        lines.append(f"{'cond':>10s} " + " ".join(f"{m:>22s}" for m in METRICS))
        for cond in CONDS:
            data = load(cond, n)
            if data is None:
                lines.append(f"{cond:>10s}  -- not evaluated yet")
                continue
            row, cells = {"cond": cond, "n": n}, []
            for m in METRICS:
                mean = st.mean(v[m] for v in data.values())
                row[m] = round(mean, 4)
                cell = fmt(m, mean)
                if cond != "base":
                    d, se = mean_se([data[s][m] - base[s][m] for s in data])
                    row[f"{m}_diff"], row[f"{m}_diff_se50"] = round(d, 4), round(se, 4)
                    cell += f" [{d:+.3f}±{se:.3f}]" if m != "skel_px" else f" [{d:+.0f}±{se:.0f}]"
                cells.append(cell)
            summary.append(row)
            lines.append(f"{cond:>10s} " + " ".join(f"{c:>22s}" for c in cells))
            for sample, values in data.items():
                per_image.append({"cond": cond, "n": n, "image": sample,
                                  "sketch": values["sketch"], **{m: values[m] for m in METRICS}})
    fields = sorted({k for r in summary for k in r}, key=lambda k: (
        k not in ("cond", "n"), METRICS.index(k.split("_diff")[0]) if k.split("_diff")[0] in METRICS else -1, k))
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
