"""Recognition of the final evaluation by rank (no GPU): top-1 / top-5 over the 300 classes and the share below 0.5.

From the w5 scores of outputs/swiftsketch_eval/final (recognition_score: CLIP probability of
the right class among the 300 CommonSketch classes; target_rank: its rank), per set
(heldout: the 600 hold-out images; opt120: the 120 of the comparison with the optimization),
method and n: top-1 (rank 1), top-5 (rank <= 5), the share of images with p(right class) < 0.5
and Recognition (mean probability); SwiftSketch the mean of the 3 seeds +- SD (and seed 0),
V2 / ControlSketch seed 0 (opt120 only). The class that came first is not in the scores
(tools/swiftsketch_recognition.py keeps only the right class's probability and rank).

OUT = outputs/swiftsketch_eval/recognition_check: ranks.csv, ranks.md
Usage: python tools/swiftsketch_recognition_check.py
"""

import csv
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "outputs/swiftsketch_eval/final"
OUT = REPO / "outputs/swiftsketch_eval/recognition_check"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
MODELS = {"cond_iii": "(iii)", "cond_ii": "(ii)", "cond_ref": "参考", "cond_i": "(i)", "public": "公開"}
OPT = {"V2": "V2", "CS": "ControlSketch"}
STATS = ("top1", "top5", "below_0.5", "Recognition")


def read(path, keep=None):
    rows = [r for r in csv.DictReader(path.open()) if keep is None or r["sample_id"] in keep]
    rank = [int(r["target_rank"]) for r in rows]
    prob = [float(r["recognition_score"]) for r in rows]
    return len(rows), {"top1": st.mean(k == 1 for k in rank), "top5": st.mean(k <= 5 for k in rank),
                       "below_0.5": st.mean(p < 0.5 for p in prob), "Recognition": st.mean(prob)}


def main():
    opt120 = {Path(line.split()[1]).stem for line in SELECTION.read_text().splitlines() if line.strip()}
    rows = []
    for set_name, keep in (("heldout", None), ("opt120", opt120)):
        for n in NS:
            for model, name in MODELS.items():
                per = [read(FINAL / f"gen/{model}/heldout/s{s}/scores/n{n}_s{s}_w5_scores.csv", keep) for s in SEEDS]
                assert len({k for k, _ in per}) == 1 and per[0][0] == (600 if keep is None else 120)
                rows.append({"set": set_name, "n": n, "method": name, "seeds": "3 seeds", "images": per[0][0],
                             **{k: st.mean(v[k] for _, v in per) for k in STATS},
                             **{f"{k}_sd": st.stdev(v[k] for _, v in per) for k in STATS},
                             **{f"{k}_s0": per[0][1][k] for k in STATS}})
            if keep is not None:
                for model, name in OPT.items():
                    k, v = read(FINAL / f"opt/{model}/scores/n{n}_s0_w5_scores.csv")
                    assert k == 120
                    rows.append({"set": set_name, "n": n, "method": name, "seeds": "seed 0", "images": k, **v,
                                 **{f"{s}_sd": "" for s in STATS}, **{f"{s}_s0": v[s] for s in STATS}})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ranks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Recognition を順位で見る（w5、300 クラス）", "",
          "top-1・top-5：正解クラスが 1 位・5 位以内の割合。p<0.5：正解クラスの確率が 0.5 未満の割合。",
          "SwiftSketch は乱数 3 つの平均 ± SD、V2・ControlSketch は乱数 0。", ""]
    for set_name, title in (("heldout", "取り分け 600 枚"), ("opt120", "最適化との比較の 120 枚")):
        md += [f"## {title}", "", "| n | 手法 | top-1 | top-5 | p<0.5 | Recognition |", "|---|---|---|---|---|---|"]
        for r in rows:
            if r["set"] == set_name:
                md.append(f"| {r['n']} | {r['method']} | " + " | ".join(
                    f"{r[k]:.3f}" + (f" ± {r[k + '_sd']:.3f}" if r[k + "_sd"] != "" else "") for k in STATS) + " |")
        md.append("")
    (OUT / "ranks.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
