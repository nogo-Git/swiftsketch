"""Unreviewed VLM weights (phase 12) against the reviewed weights (D0b v2), seed 0.

Same evaluation as every other table: F4 / P4 / R4 from the edge P/R/F CSVs,
Coverage and Recognition from the evaluator CSVs, DreamSIM / MS-SSIM from the
perceptual JSONs. Per n:

    current, VLM    mean over the 50 images
    VLM - current   paired over the same images, mean +- SE (se50)
    seed SD         SD over seeds 0-2 of the per-seed means of D0b v2, the run-to-run
                    spread the difference should be read against

Writes outputs/analysis/vlm_weights/{summary.txt, per_image.csv}.
"""

import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import summarize_three_seeds as seeds  # noqa: E402

OUT_DIR = seeds.ANALYSIS / "vlm_weights"
METRICS = seeds.METRICS


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["VLM = unreviewed VLM weights (configs/element_weights_raw/tables_orig); "
             "current = reviewed weights (D0b v2). Seed 0, 50 images.",
             "Δ = VLM − current, paired, mean ± SE over images; seed SD = SD over seeds 0-2 "
             "of the per-seed means of D0b v2. DreamSIM: lower is better."]
    rows = []
    for n in seeds.NS:
        current = seeds.load("D0b", n, 0)
        vlm = seeds.load("VLMW", n, 0)
        runs = [seeds.load("D0b", n, s) for s in seeds.SEEDS]
        lines.append(f"\n## n = {n}")
        lines.append(f"{'':16s} " + " ".join(f"{m:>13s}" for m in METRICS))
        lines.append(f"{'current':16s} " + " ".join(
            f"{st.mean(v[m] for v in current.values()):13.3f}" for m in METRICS))
        lines.append(f"{'VLM':16s} " + " ".join(
            f"{st.mean(v[m] for v in vlm.values()):13.3f}" for m in METRICS))
        diffs = [seeds.paired(vlm, current, m) for m in METRICS]
        lines.append(f"{'VLM − current':16s} " + " ".join(f"{seeds.fmt_diff(d):>13s}" for d in diffs)
                     + f"   ({diffs[0][2]} images)")
        lines.append(f"{'seed SD (D0b)':16s} " + " ".join(
            f"{seeds.seed_summary(runs, m)[1]:13.3f}" for m in METRICS))
        for label, data in (("current", current), ("VLM", vlm)):
            rows += [{"n": n, "condition": label, "image": k,
                      **{m: v[m] for m in METRICS}} for k, v in sorted(data.items())]
    with (OUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
