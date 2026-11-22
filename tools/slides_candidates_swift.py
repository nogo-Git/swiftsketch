"""スライドの SwiftSketch の生成例（16 本）で、ライオン（lion_1964）の段を差し替える候補（GPU なし、既存の出力だけ）。

対象：outputs/opt_compare/selection.txt の 120 枚のうち bird, dog, elephant, fish, lion（各 20 枚）。
出所は作業 B（tools/make_slides_kenkyukai.py）と同じ：V2 = outputs/opt_compare/runs/T16_s0、SwiftSketch (ii)・(iii) =
outputs/swiftsketch_eval/final（cond_ii, cond_iii、heldout、seed 0、太さ 5.0 の評価）、目の再現率 =
outputs/swiftsketch_eval/element_recall/recall.csv（要素 eyes、elephant は eye）。

基準（画像を見る前に、この順で機械的に絞る）
    1. V2 の n = 16 の (a')_turn（11/5 の turn 版：(a) r2 d = 6 かつ曲がりの合計 ≥ 3.0 rad の線、
       svg_logs/svg_iter2000.svg、その run の SAM 3 のマスク）が 0 本
    2. (iii) の n = 16 の F4 と、そのクラスの 20 枚の中央値との差の絶対値が小さい順
    各クラスで 1 を満たす画像から 2 の小さい順に 2 枚（1 を満たすのが 2 枚未満なら、絡まり 1 本まで広げ、
    その画像は relaxed = 1 と記す）。参考に (iii) − (ii) の外形の再現率と、(iii) の目の再現率も載せる。

出力（outputs/slides_kenkyukai/candidates_swift/）
    all_images.csv     100 枚すべての値
    candidates.csv     選んだ 10 枚
    contact_sheet.png  1 画像 1 行「入力 / 提案手法（最適化、V2）/ SwiftSketch (ii) / SwiftSketch (iii)」、n = 16
    images/            作業 B と同じ形式・ファイル名：<画像>_in.png、<画像>_{v2,ssii,ssiii}_n16.{png,svg}
    sources.json, summary.json, candidates_swift.zip

Usage: python tools/slides_candidates_swift.py
"""

import csv
import json
import statistics as st
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402
from slides_candidates_example import a_turn_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai/candidates_swift"
OPT = mk.OPT
FINAL = mk.FINAL
CLASSES = ("bird", "dog", "elephant", "fish", "lion")
EYE = {"elephant": "eye"}
PER_CLASS = 2
COLUMNS = [("in", "入力"), ("v2", "提案手法（最適化、V2）"), ("ssii", "SwiftSketch (ii)"), ("ssiii", "SwiftSketch (iii)")]


def v2_run(c, s, n=16):
    return OPT / f"runs/T{n}_s0/{c}/{s}/{s}_{n}_strokes_T{n}_s0"


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    sel = [line.split() for line in (OPT / "selection.txt").read_text().splitlines() if line.strip()]
    per = {}
    for r in mk.rows_of(FINAL / "summary/per_image.csv"):
        if r["set"] == "heldout" and r["seed"] == "0" and r["width"] == "w5" and r["method"] in ("cond_ii", "cond_iii") \
                and r["n"] == "16":
            per[(r["method"], r["sample"])] = r
    eyes = {}
    for r in mk.rows_of(mk.RECALL):
        if r["element"] == EYE.get(r["class"], "eyes") and r["seed"] == "0" and r["n"] == "16" \
                and r["method"] in ("cond_ii", "cond_iii"):
            eyes[(r["method"], r["sample"])] = float(r["recall"])
    table, picks, info = [], [], {}
    for c in CLASSES:
        samples = [Path(f).stem for cc, f in sel if cc == c]
        if len(samples) != 20:
            raise SystemExit(f"{c}: {len(samples)} images")
        f4 = {s: float(per[("cond_iii", s)]["F4"]) for s in samples}
        med = st.median(f4.values())
        rows = []
        for s in samples:
            with np.load(OPT / "inputs" / c / f"{s}.npz", allow_pickle=True) as d:
                fg = d["mask"]
            a_turn, a_r2, strokes = a_turn_of(v2_run(c, s), OPT / "runs/_semantic_cache", fg)
            row = {"image": s, "class": c, "V2_n16_a_turn": a_turn, "V2_n16_a_r2": a_r2, "V2_n16_strokes": strokes,
                   "median_F4_iii": round(med, 4), "abs_F4_iii_minus_median": round(abs(f4[s] - med), 4)}
            for m, k in (("cond_ii", "ii"), ("cond_iii", "iii")):
                r = per[(m, s)]
                row.update({f"{k}_F4": round(float(r["F4"]), 4), f"{k}_Recognition": round(float(r["Recognition"]), 4),
                            f"{k}_R_out": round(float(r["R_out"]), 4),
                            f"{k}_eyes": "" if (m, s) not in eyes else round(eyes[(m, s)], 4)})
            row["R_out_iii_minus_ii"] = round(row["iii_R_out"] - row["ii_R_out"], 4)
            rows.append(row)
        rows.sort(key=lambda r: (r["abs_F4_iii_minus_median"], r["image"]))
        chosen = [r for r in rows if r["V2_n16_a_turn"] == 0][:PER_CLASS]
        relaxed = len(chosen) < PER_CLASS
        if relaxed:
            chosen += [r for r in rows if r["V2_n16_a_turn"] == 1][:PER_CLASS - len(chosen)]
        for r in rows:
            r["relaxed"] = int(relaxed and r in chosen and r["V2_n16_a_turn"] == 1)
            r["picked"] = int(r in chosen)
        info[c] = {"median_F4_iii_n16": med, "a_turn_0": sum(r["V2_n16_a_turn"] == 0 for r in rows), "relaxed": relaxed}
        table += rows
        picks += chosen
    fields = list(table[0])
    for name, rows in (("all_images", table), ("candidates", picks)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # 画像（作業 B と同じ描き方）
    sources, diffs = [], []
    for p in picks:
        c, s = p["class"], p["image"]
        src_in = v2_run(c, s) / "input.png"
        mk.input_png(src_in, OUT / "images" / f"{s}_in.png")
        sources.append({"image": s, "file": f"{s}_in.png", "source": mk.rel(src_in)})
        svg = v2_run(c, s) / "final_svg.svg"
        mk.svg_png(svg.read_text(), OUT / "images" / f"{s}_v2_n16.png", OUT / "images" / f"{s}_v2_n16.svg", f"{s} v2")
        sources.append({"image": s, "file": f"{s}_v2_n16.png", "source": mk.rel(svg)})
        for key, m in (("ssii", "cond_ii"), ("ssiii", "cond_iii")):
            src = FINAL / f"gen/{m}/heldout/s0/{c}/{s}/n16_s0.svg"
            mk.svg_png(mk.swift_to_512(src.read_text(), str(src)), OUT / "images" / f"{s}_{key}_n16.png",
                       OUT / "images" / f"{s}_{key}_n16.svg", f"{s} {key}")
            ref = np.asarray(Image.open(src.with_name("n16_s0_w5.png")).convert("L"), dtype=float)
            mine = np.asarray(Image.open(OUT / "images" / f"{s}_{key}_n16.png").convert("L")
                              .resize((512, 512), Image.LANCZOS), dtype=float)
            diffs.append(float(np.abs(ref - mine).mean()))
            sources.append({"image": s, "file": f"{s}_{key}_n16.png", "source": mk.rel(src) + "（512・太さ 5.0 に描き直し）",
                            "mean_abs_diff_vs_eval_w5": diffs[-1]})
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    rows = [(f"{p['image']}" + ("\n(絡まり 1 まで)" if p["relaxed"] else ""),
             [OUT / "images" / (f"{p['image']}_in.png" if k == "in" else f"{p['image']}_{k}_n16.png") for k, _ in COLUMNS])
            for p in picks]
    mk.sheet(rows, [h for _, h in COLUMNS], OUT / "contact_sheet.png", label_w=300)
    summary = {"classes": info, "picked": [p["image"] for p in picks],
               "max_mean_abs_diff_vs_eval_w5": max(diffs)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(OUT / "candidates_swift.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("candidates.csv", "all_images.csv", "contact_sheet.png", "sources.json", "summary.json"):
            z.write(OUT / name, name)
        for f in sorted((OUT / "images").iterdir()):
            z.write(f, f"images/{f.name}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
