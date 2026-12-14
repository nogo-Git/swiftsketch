#!/usr/bin/env python3
"""主表（outputs/main_v2）と Seen / Unseen の大規模評価の V2・ControlSketch の線幅を、既存の出力から数える（ユーザーの 12/15 の依頼）。

読むだけ（CPU、GPU なし）：
  - 主表：outputs/main_v2/summary/per_image.csv の V2・CS の sketch（final_sketch.png）と同じ実行の config.npy（width・render_size・
    output_svg_size）と final_svg.svg（stroke-width・width・height）
  - Seen / Unseen：outputs/seen_unseen_large/report_20261212_2147/per_image.csv の V2・CS の sketch（n<n>_s0_w5.png）の隣の
    n<n>_s0.svg（評価のために cairosvg で描いた SVG の写し）の stroke-width・width・height。最適化の実行の config.npy は
    outputs/seen_unseen_large/{v2_seen,v2_unseen}/runs と outputs/opt_compare/runs のもの
  - config.npy は 1 個の読み込みに約 0.5 秒かかる（大きな配列を含む）ので、条件（手法 × n、または実行のディレクトリ）ごとに
    名前順で最初の SAMPLE 個だけ読む。SVG の stroke-width は全件を調べる
  - 描いた PNG の線の太さの目安：インクの画素（どれかのチャンネルが 128 未満）の数 ÷ skel_px（細線化した線の画素数）。各組 20 枚
出力（新しいファイル）：outputs/seen_unseen_large/stroke_width_check.md

    /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/check_stroke_width_eval.py
"""

import csv
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/seen_unseen_large/stroke_width_check.md"
MAIN = REPO / "outputs/main_v2/summary/per_image.csv"
SU = REPO / "outputs/seen_unseen_large/report_20261212_2147/per_image.csv"
RUN_ROOTS = [REPO / "outputs/seen_unseen_large/v2_seen/runs", REPO / "outputs/seen_unseen_large/v2_unseen/runs",
             REPO / "outputs/opt_compare/runs"]
SAMPLE = 15


def svg_attrs(text):
    widths = tuple(sorted(set(re.findall(r'stroke-width="([^"]*)"', text))))
    size = re.search(r'<svg[^>]*\swidth="([^"]*)"[^>]*\sheight="([^"]*)"', text)
    return widths, (size.group(1), size.group(2)) if size else None


def config_of(run_dir):
    c = np.load(run_dir / "config.npy", allow_pickle=True).item()
    return (c.get("width"), c.get("render_size"), c.get("output_svg_size"))


def thickness(png, skel_px):
    a = np.asarray(Image.open(png).convert("RGB"))
    ink = int((a.min(axis=2) < 128).sum())
    return ink / max(float(skel_px), 1.0)


def main():
    assert not OUT.exists(), OUT
    lines = ["# 線幅の確認（主表と Seen / Unseen の大規模評価、V2・ControlSketch）", "",
             "`tools/check_stroke_width_eval.py`（CPU、既存の出力を読むだけ）。", ""]

    # 主表
    cfg, svg, thick = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    seen_cfg = Counter()
    with open(MAIN) as f:
        for r in csv.DictReader(f):
            if r["method"] not in ("V2", "CS"):
                continue
            m = r["method"]
            run = Path(r["sketch"]).parent
            key = (m, r["n"])
            if seen_cfg[key] < SAMPLE:
                seen_cfg[key] += 1
                cfg[m][config_of(run)] += 1
            svg[m][svg_attrs((run / "final_svg.svg").read_text())] += 1
            if len(thick[m]) < 20:
                thick[m].append(thickness(r["sketch"], r["skel_px"]))
    lines += ["## 主表（outputs/main_v2/summary/per_image.csv、評価は各実行の final_sketch.png）", "",
              "| 手法 | 実行の数（SVG） | config.npy（n ごとに SAMPLE 個）の (width, render_size, output_svg_size) | final_svg.svg の (stroke-width, (width, height)) | PNG のインク ÷ skel_px（20 枚の平均） |",
              "|---|---|---|---|---|"]
    for m in ("V2", "CS"):
        lines.append(f"| {m} | {sum(svg[m].values())} | {dict(cfg[m])} | {dict(svg[m])} | {st.mean(thick[m]):.2f} |")
    lines.append("")

    # Seen / Unseen：評価の SVG
    svg2, thick2, n_rows = defaultdict(Counter), defaultdict(list), Counter()
    with open(SU) as f:
        for r in csv.DictReader(f):
            if r["method"] not in ("V2", "CS"):
                continue
            k = (r["set"], r["method"])
            png = Path(r["sketch"])
            n_rows[k] += 1
            svg2[k][svg_attrs((png.parent / f"n{r['n']}_s0.svg").read_text())] += 1
            if len(thick2[k]) < 20:
                thick2[k].append(thickness(png, r["skel_px"]))
    lines += ["## Seen / Unseen（report_20261212_2147/per_image.csv、評価は cairosvg で 512 に描いた n<n>_s0_w5.png）", "",
              "| 組 | 行の数 | 描いた SVG の (stroke-width, (width, height)) | PNG のインク ÷ skel_px（20 枚の平均） |", "|---|---|---|---|"]
    for k in sorted(n_rows):
        lines.append(f"| {k[0]} {k[1]} | {n_rows[k]} | {dict(svg2[k])} | {st.mean(thick2[k]):.2f} |")
    lines.append("")

    # Seen / Unseen：最適化の実行の config.npy
    lines += ["## Seen / Unseen の最適化の実行の config.npy（条件ごとに名前順で SAMPLE 個、(width, render_size, output_svg_size) ごとの数）", "",
              "| 場所 | 条件 | 数 | config |", "|---|---|---|---|"]
    for root in RUN_ROOTS:
        if not root.exists():
            lines.append(f"| `{root.relative_to(REPO)}` | — | 0 | 無い |")
            continue
        by = defaultdict(Counter)
        for cond_dir in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")):
            for p in sorted(cond_dir.glob("*/*/*/config.npy"))[:SAMPLE]:
                by[cond_dir.name][config_of(p.parent)] += 1
        for cond in sorted(by):
            lines.append(f"| `{root.relative_to(REPO)}` | {cond} | {sum(by[cond].values())} | {dict(by[cond])} |")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
