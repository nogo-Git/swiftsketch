"""スライドの例（既存手法の問題・研究目的・定性評価）に使う画像の候補（GPU なし、既存の出力だけ）。

対象：主表の 50 枚、seed 0。ControlSketch = outputs/analysis/v2_kmeans_p4_eval_inputs/KM_n<n>_s0.csv、
V2 = outputs/main_v2/analysis/V2_n<n>_s0_eval_inputs/V2_n<n>_s0.csv（評価に使った final_sketch.png と
同じ run の final_svg.svg）。

指標（画像を見る前に、この順で機械的に並べる）
    部位の再現率   tools/part_recall_c2.py と同じ方法：部位 k の SAM 3 のマスク（C2 の run の意味キャッシュ、
                   元の座標系に戻したもの）の輪郭から、外形（SDXL のマスクの境界）の 4 px 以内を除き、
                   細線化したスケッチの 4 px 以内にある輪郭画素の割合。輪郭が 30 画素未満の部位は除く。
                   参照は n = 16 の C2 の run（n = 32 の run の参照と同じことを確かめる）
    絡まり         11/5 の turn 版 (a')_turn：V2 n16 の svg_logs/svg_iter2000.svg（最適化の座標系）で、
                   (a) r2 d = 6（tools/tangle_common.py、EXCLUSIVE）かつ曲がりの合計 turn ≥ 3.0 rad の線の本数。
                   部位のインスタンスは V2 の run の意味キャッシュ（tools/tangle_fix_eval.py と同じ）
    F4             主表の edge_prf（sigma 4）

基準（閾値は画像を見る前に決めた）
    1. CS n32 − CS n16 ≥ T1（0.2）
    2. V2 n16 − CS n16 ≥ T2（0.2）
    3. V2 n16 の (a')_turn ≤ T3（1 本）
    1〜3 を満たす（画像, 部位）を 2 の差の大きい順に並べ、クラスが重ならない上位 10 枚。

出力（outputs/slides_kenkyukai/candidates_example/）
    all_pairs.csv        全（画像, 部位）の値と基準を満たすか
    candidates.csv       選んだ 10 枚
    contact_sheet.png    1 画像 1 行「入力 / CS n32 / CS n16 / V2 n32 / V2 n16」、1 セル 1024 px、
                         欠けた部位の位置に赤い丸（その部位の SAM 3 のマスクの外接円）
    images/              <画像>_in.png、<画像>_{cs,v2}_n{16,32}.{png,svg}（作業 A と同じ形式：512 の SVG を
                         線の太さそのままで 1024 px に描画、入力は input.png を Lanczos で 1024 に拡大）
    sources.json         各ファイルの元
    candidates_example.zip

Usage: python tools/slides_candidates_example.py
"""

import csv
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402
import part_recall_c2 as pr  # noqa: E402
import tangle_common  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402
from tangle_common import load_instances, parse_svg, point_dists, sample_bezier, straddle  # noqa: E402

tangle_common.EXCLUSIVE = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai/candidates_example"
MAIN = ROOT / "outputs/main_v2"
ANALYSIS = ROOT / "outputs/analysis"
SAMPLES = ROOT / "SDXL_samples"
T1, T2, T3 = 0.2, 0.2, 1
TOP = 10
TURN_TH, D_R2 = 3.0, 6
PX = 1024
COLUMNS = [("in", None, "入力"), ("cs", 32, "CS n32"), ("cs", 16, "CS n16"), ("v2", 32, "V2 n32"), ("v2", 16, "V2 n16")]


def eval_inputs(key, n):
    path = (ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s0.csv" if key == "cs"
            else MAIN / f"analysis/V2_n{n}_s0_eval_inputs/V2_n{n}_s0.csv")
    return {r["sample_id"]: r for r in pr.rows_of(path)}


def f4(key):
    path, tag = ((ANALYSIS / "v2_kmeans_p4_edge_prf.csv", "KM_n16_s0") if key == "cs"
                 else (MAIN / "analysis/V2_n16_s0_edge_prf.csv", "V2_n16_s0"))
    return {r["sample_id"]: float(r["f_score"]) for r in pr.rows_of(path)
            if r["condition"] == tag and float(r["sigma"]) == 4.0}


def masks_and_contours(cls, sample):
    """part_recall_c2.reference(16) と同じ輪郭、あわせて元の座標系のマスク。"""
    run = pr.run_dir(pr.C2_RUNS[16], cls, sample)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run / "config.npy", allow_pickle=True).item()
    z = np.load(run.parents[3] / "_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz")
    names = list(z["names"])
    masks = {p["name"]: to_original(z[f"mask_{names.index(p['name']):04d}"], config)
             for p in meta["effective_parts"] if p["name"] != "outline"}
    contours, outline = pr.reference(16, cls, sample)
    again, _ = pr.reference(32, cls, sample)
    same32 = list(again) == list(contours) and all((again[k] == contours[k]).all() for k in contours)
    for k, m in masks.items():
        edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
        near = distance_transform_edt(~outline) <= pr.SIGMA
        if not ((edge & ~near) == contours[k]).all():
            raise SystemExit(f"{sample} {k}: mask contour differs from part_recall_c2.reference")
    return masks, contours, same32


def near_ink(row):
    ink = load_ink(Path(row["sketch_image"]), INK_THRESHOLD, True)
    return distance_transform_edt(~ink) <= pr.SIGMA


def turn_count(row, cls, sample):
    fg = np.load(SAMPLES / cls / f"{sample}.npz", allow_pickle=True)["mask"]
    return a_turn_of(Path(row["sketch_image"]).parent, MAIN / "runs/_semantic_cache", fg)


def a_turn_of(run, cache_root, fg):
    """(a')_turn, (a) r2 and the stroke count of an optimization run (svg_logs/svg_iter2000.svg, the run's own
    SAM 3 masks file in cache_root/<cache_hash>/masks_<segmentation_key>.npz, fg only for the minimum area)"""
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    path = cache_root / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz"
    if not path.exists():
        raise SystemExit(f"{path} missing")
    real = tangle_common.glob  # a cache may hold several masks files: the run's own (segmentation_key)
    tangle_common.glob = type("G", (), {"glob": staticmethod(lambda pattern: [str(path)])})
    try:
        insts = load_instances(path.parent, fg)
    finally:
        tangle_common.glob = real
    cp = parse_svg((run / "svg_logs/svg_iter2000.svg").read_text())
    pts = sample_bezier(cp)
    flags, _ = straddle(insts, point_dists(insts, pts), D_R2)
    seg = np.diff(pts, axis=1)
    ang = np.arctan2(seg[..., 1], seg[..., 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(ang, axis=1)))).sum(axis=1)
    return int((flags & (turn >= TURN_TH)).sum()), int(flags.sum()), len(cp)


def circle(mask):
    ys, xs = np.nonzero(mask)
    (x, y), r = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32))
    return float(x), float(y), float(r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    rows = {(k, n): eval_inputs(k, n) for k in ("cs", "v2") for n in (16, 32)}
    samples = sorted(rows[("v2", 16)])
    if len(samples) != 50 or any(sorted(r) != samples for r in rows.values()):
        raise SystemExit("the four eval inputs do not list the same 50 images")
    f4_cs, f4_v2 = f4("cs"), f4("v2")
    # 既存の part_recall_c2 の CS の値との照合
    old = {(r["image"], r["element"], int(r["n"])): float(r["recall"])
           for r in pr.rows_of(ROOT / "outputs/review_c2c3/part_recall/per_element.csv") if r["cond"] == "CS"}
    pairs, circles, checks = [], {}, {"ref32_same": 0, "cs_vs_part_recall_max_diff": 0.0, "cs_compared": 0}
    for sample in samples:
        cls = rows[("v2", 16)][sample]["class_name"]
        masks, contours, same32 = masks_and_contours(cls, sample)
        checks["ref32_same"] += same32
        near = {kn: near_ink(rows[kn][sample]) for kn in rows}
        a_turn, a_r2, strokes = turn_count(rows[("v2", 16)][sample], cls, sample)
        for k, c in contours.items():
            if c.sum() < pr.MIN_PX:
                continue
            r = {kn: pr.recall(c, near[kn]) for kn in near}
            for n in (16, 32):
                if (sample, k, n) in old:
                    checks["cs_compared"] += 1
                    checks["cs_vs_part_recall_max_diff"] = max(checks["cs_vs_part_recall_max_diff"],
                                                               abs(round(r[("cs", n)], 4) - old[(sample, k, n)]))
            d1, d2 = r[("cs", 32)] - r[("cs", 16)], r[("v2", 16)] - r[("cs", 16)]
            pairs.append({"image": sample, "class": cls, "part": k, "contour_px": int(c.sum()),
                          "CS_n32": round(r[("cs", 32)], 4), "CS_n16": round(r[("cs", 16)], 4),
                          "V2_n16": round(r[("v2", 16)], 4), "V2_n32": round(r[("v2", 32)], 4),
                          "CS32_minus_CS16": round(d1, 4), "V2n16_minus_CS16": round(d2, 4),
                          "F4_CS_n16": round(f4_cs[sample], 4), "F4_V2_n16": round(f4_v2[sample], 4),
                          "V2_n16_a_turn": a_turn, "V2_n16_a_r2": a_r2, "V2_n16_strokes": strokes,
                          "c1": d1 >= T1, "c2": d2 >= T2, "c3": a_turn <= T3})
            circles[(sample, k)] = circle(masks[k])
    pairs.sort(key=lambda p: -p["V2n16_minus_CS16"])
    ok = [p for p in pairs if p["c1"] and p["c2"] and p["c3"]]
    picks, seen = [], set()
    for p in ok:
        if p["class"] not in seen:
            seen.add(p["class"])
            picks.append(p)
        if len(picks) == TOP:
            break
    for name, table in (("all_pairs", pairs), ("candidates", picks)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(table)

    # 画像（作業 A と同じ形式）
    sources = []
    for p in picks:
        s = p["image"]
        src = Path(rows[("v2", 16)][s]["sketch_image"]).parent / "input.png"
        ds = {mk.md5(Path(rows[kn][s]["sketch_image"]).parent / "input.png") for kn in rows}
        if len(ds) != 1:
            raise SystemExit(f"{s}: input.png differs between runs")
        mk.input_png(src, OUT / "images" / f"{s}_in.png")
        sources.append({"image": s, "file": f"{s}_in.png", "source": mk.rel(src)})
        for k, n in ((k, n) for k in ("cs", "v2") for n in (16, 32)):
            svg = Path(rows[(k, n)][s]["sketch_image"]).parent / "final_svg.svg"
            stem = f"{s}_{k}_n{n}"
            mk.svg_png(svg.read_text(), OUT / "images" / f"{stem}.png", OUT / "images" / f"{stem}.svg", f"{s} {k} n{n}")
            sources.append({"image": s, "file": f"{stem}.png", "source": mk.rel(svg)})
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))

    # 一覧
    gap, label_w, head_h = 24, 420, 110
    w = label_w + len(COLUMNS) * PX + (len(COLUMNS) + 1) * gap
    h = head_h + len(picks) * (PX + gap) + gap
    sheet = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(sheet)
    f, fs = mk.font(56), mk.font(40)
    for j, (_, _, text) in enumerate(COLUMNS):
        x = label_w + gap + j * (PX + gap)
        d.text((x + (PX - d.textlength(text, font=f)) / 2, 24), text, fill="black", font=f)
    for i, p in enumerate(picks):
        s, y = p["image"], head_h + i * (PX + gap)
        for t, line in enumerate([s, p["part"], f"CS32 {p['CS_n32']:.2f}", f"CS16 {p['CS_n16']:.2f}",
                                  f"V2 16 {p['V2_n16']:.2f}", f"絡まり {p['V2_n16_a_turn']}"]):
            d.text((16, y + 300 + t * 60), line, fill="black", font=fs)
        cx, cy, r = (v * PX / 512 for v in circles[(s, p["part"])])
        for j, (k, n, _) in enumerate(COLUMNS):
            x = label_w + gap + j * (PX + gap)
            name = f"{s}_in.png" if k == "in" else f"{s}_{k}_n{n}.png"
            sheet.paste(Image.open(OUT / "images" / name).convert("RGB"), (x, y))
            d.rectangle([x - 2, y - 2, x + PX + 1, y + PX + 1], outline="#BFBFBF", width=3)
            if k != "in":
                d.ellipse([x + cx - r - 6, y + cy - r - 6, x + cx + r + 6, y + cy + r + 6], outline="#E0302A", width=6)
    sheet.save(OUT / "contact_sheet.png")

    summary = {"thresholds": {"T1 CS32-CS16": T1, "T2 V2n16-CS16": T2, "T3 a_turn": T3},
               "pairs": len(pairs), "c1": sum(p["c1"] for p in pairs), "c1c2": sum(p["c1"] and p["c2"] for p in pairs),
               "c1c2c3": len(ok), "classes_with_c1c2c3": sorted({p["class"] for p in ok}),
               "picked": [p["image"] + "/" + p["part"] for p in picks], **checks}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(OUT / "candidates_example.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("candidates.csv", "all_pairs.csv", "contact_sheet.png", "sources.json", "summary.json"):
            z.write(OUT / name, name)
        for p in sorted((OUT / "images").iterdir()):
            z.write(p, f"images/{p.name}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
