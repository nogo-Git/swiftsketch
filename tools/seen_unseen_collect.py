"""Seen / Unseen large evaluation: per-image values and tables (CPU; outputs/seen_unseen_large/).

The metrics are those of the final evaluation, computed by the same, unchanged code:
    F4 / P4 / R4 / skel_px (= the amount of line: thinned ink pixels)   tools/measure_edge_prf.py,
        sigma 4, against the TEED edges of the masked image (tools/swiftsketch_eval.py score)
    Recognition, and CLIP Top-1 / Top-3   tools/swiftsketch_recognition.py (CLIP ViT-L/14, 300
        classes, its default prompts): Recognition = the probability of the true class,
        Top-1 = target_rank == 1, Top-3 = target_rank <= 3 (target_rank of the same CSV)
    DreamSim, MS-SSIM   compute_xdog_perceptual_scores.py
    R_out, R_elem   tools/swiftsketch_final_summary.py part_recall (outline / element contours
        within 4 px of the thinned sketch; elements of the SAM 3 masks)
Scores of a generation directory are read from GEN/scores/<tag>_{edge_prf.csv,scores.csv,
perceptual.json} (swiftsketch_final_summary.score_dir_rows) plus target_rank.

Commands
    verify      before the real runs, on the 120 of outputs/opt_compare (V2 and ControlSketch, seed 0,
                w5), with no GPU:
                  1. for 3 images, F4 / P4 / R4 / skel_px computed again with measure_edge_prf.py
                     (this Python) from the w5 PNG and the TEED reference, and R_out / R_elem again
                     with part_recall, against outputs/swiftsketch_eval/final/summary/per_image.csv
                  2. the per-n table of the 120 (this script's collect + table) against the V2 / CS
                     rows of outputs/swiftsketch_eval/final/summary/opt120.csv (3 decimals)
                writes OUT/verify/verify.md

Usage: ~/venvs/sul_cpu/bin/python tools/seen_unseen_collect.py verify
"""

import csv
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_final_summary as fs  # noqa: E402

OUT = REPO / "outputs/seen_unseen_large"
FINAL = REPO / "outputs/swiftsketch_eval/final"
NS = (16, 24, 32)
METRICS = ("F4", "P4", "R4", "Recognition", "Top1", "Top3", "DreamSim", "MS-SSIM", "skel_px", "R_out", "R_elem")
VERIFY_SAMPLES = (("bird", "bird_1319"), ("dog", None), ("lion", None))   # None: the first of the class in the 120


def rank_rows(gen, tag):
    """{sample: target_rank} from GEN/scores/<tag>_scores.csv"""
    return {r["sample_id"]: int(r["target_rank"]) for r in fs.csv_rows(Path(gen) / "scores" / f"{tag}_scores.csv")}


def collect_dir(gen, tag, samples, reference, meta):
    """per-image rows of one generation directory and tag, for the (class, sample) pairs given"""
    scores = fs.score_dir_rows(Path(gen), tag)
    ranks = rank_rows(gen, tag)
    rows = []
    for cls, sample in samples:
        if sample not in scores:
            raise SystemExit(f"{gen} {tag}: {sample} not scored")
        item = dict(scores[sample], sample=sample)
        if item["class"] != cls:
            raise SystemExit(f"{gen} {tag} {sample}: class {item['class']} != {cls}")
        item["Top1"] = float(ranks[sample] == 1)
        item["Top3"] = float(ranks[sample] <= 3)
        fs.part_recall(item, reference)
        item.update(meta, source=str(Path(gen) / "scores" / tag))
        rows.append(item)
    return rows


def table(rows, keys=("method", "n")):
    """mean over images (after the mean over seeds per image) per keys"""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), {}).setdefault(r["sample"], []).append(r)
    out = []
    for key, per_sample in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row = dict(zip(keys, key), images=len(per_sample))
        for m in METRICS:
            vals = [st.mean(float(x[m]) for x in rs) for rs in per_sample.values()]
            vals = [v for v in vals if not math.isnan(v)]
            row[m] = st.mean(vals) if vals else float("nan")
        out.append(row)
    return out


def opt120_rows():
    samples = [(c, Path(f).stem) for c, f in fs.rows_of(FINAL / "lists/opt120.txt")]
    ref = fs.HeldoutReference()
    rows = []
    for method in ("V2", "CS"):
        for n in NS:
            rows += collect_dir(FINAL / "opt" / method, f"n{n}_s0_w5", samples, ref,
                                {"method": method, "set": "opt120", "seed": 0, "n": n})
    return rows, samples


def verify():
    d = OUT / "verify"
    d.mkdir(parents=True, exist_ok=True)
    lines = ["# 集計の確かめ（最適化との比較の 120 枚、GPU なし）", ""]
    ok = True
    per_image = {(r["method"], int(r["n"]), r["sample"]): r for r in fs.csv_rows(FINAL / "summary/per_image.csv")
                 if r["set"] == "opt120" and r["width"] == "w5" and r["seed"] == "0"}
    rows, samples = opt120_rows()
    picks = []
    for cls, sample in VERIFY_SAMPLES:
        picks.append(sample or next(s for c, s in samples if c == cls))

    # 1. per image, computed again
    lines += ["## 1. 画像ごとの値を計算し直す（3 枚 × V2・CS × n 3 つ）", "",
              "F4・P4・R4・skel_px は measure_edge_prf.py を w5 の PNG と TEED の参照から実行し直した値。"
              "R_out・R_elem は part_recall で計算し直した値。Recognition・Top-1・Top-3 は保存済みの scores.csv から読んだ値"
              "（Top は target_rank から）。既存の per_image.csv との差の絶対値の最大を書く。", "",
              "| 手法 | n | 画像 | F4 | P4 | R4 | skel_px | R_out | R_elem | Recognition | rank |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    inputs = d / "inputs"
    inputs.mkdir(exist_ok=True)
    max_diff = 0.0
    for method in ("V2", "CS"):
        for n in NS:
            tag = f"n{n}_s0_w5"
            cond = f"{method}_{tag}"
            with (inputs / f"{cond}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
                for s in picks:
                    c = next(c for c, x in samples if x == s)
                    w.writerow([REPO / f"outputs/swiftsketch_eval/refs/heldout/{c}/{s}.png",
                                FINAL / f"opt/{method}/{c}/{s}/{tag}.png", c, n, s])
            prf_csv = d / f"{cond}_edge_prf.csv"
            subprocess.run([sys.executable, str(REPO / "tools/measure_edge_prf.py"), "--inputs", str(inputs),
                            "--conditions", cond, "--teed", str(REPO / "outputs/swiftsketch_eval/refs/heldout/teed"),
                            "--output", str(prf_csv)], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
            again = {r["sample_id"]: r for r in fs.csv_rows(prf_csv) if float(r["sigma"]) == fs.SIGMA}
            for s in picks:
                old = per_image[(method, n, s)]
                mine = next(r for r in rows if r["method"] == method and r["n"] == n and r["sample"] == s)
                new = {"F4": float(again[s]["f_score"]), "P4": float(again[s]["precision"]),
                       "R4": float(again[s]["recall"]), "skel_px": int(again[s]["n_sketch_px"]),
                       "R_out": mine["R_out"], "R_elem": mine["R_elem"], "Recognition": mine["Recognition"]}
                diffs = {k: abs(float(old[k]) - float(v)) for k, v in new.items()}
                max_diff = max(max_diff, *diffs.values())
                lines.append(f"| {method} | {n} | {s} | " + " | ".join(
                    f"{new[k]:.4f}（差 {diffs[k]:.1e}）" if k != "skel_px" else f"{new[k]}（差 {diffs[k]:.0f}）"
                    for k in ("F4", "P4", "R4", "skel_px", "R_out", "R_elem", "Recognition"))
                    + f" | {rank_rows(FINAL / 'opt' / method, tag)[s]} |")
    ok &= max_diff < 1e-9
    lines += ["", f"差の最大：{max_diff:.2e}（{'一致' if max_diff < 1e-9 else '不一致'}）", ""]

    # 2. the table of the 120
    lines += ["## 2. 120 枚の表（この集計 vs 既存の opt120.csv、小数 3 桁）", "",
              "| n | 手法 | 指標 | この集計 | 既存 | 一致 |", "|---|---|---|---|---|---|"]
    old_rows = {(int(r["n"]), r["method"]): r for r in fs.csv_rows(FINAL / "summary/opt120.csv")
                if r["method"] in ("V2", "CS")}
    mism = 0
    for r in table(rows):
        old = old_rows[(r["n"], r["method"])]
        if int(old["images"]) != r["images"]:
            mism += 1
            lines.append(f"| {r['n']} | {r['method']} | images | {r['images']} | {old['images']} | × |")
        for m in fs.METRICS:
            mine = fs.fmt(r[m], m)
            same = mine == old[m]
            mism += not same
            lines.append(f"| {r['n']} | {r['method']} | {m} | {mine} | {old[m]} | {'○' if same else '×'} |")
    ok &= mism == 0
    lines += ["", f"不一致：{mism} 件", "",
              "Top-1・Top-3（既存の表にない列。この集計の値）：" + "、".join(
                  f"{r['method']} n{r['n']} {r['Top1']:.3f}/{r['Top3']:.3f}" for r in table(rows)), "",
              f"結果：{'すべて一致' if ok else '不一致あり'}"]
    (d / "verify.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-6:]))
    return 0 if ok else 1


def main():
    if sys.argv[1:] == ["verify"]:
        return verify()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
