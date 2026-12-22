#!/usr/bin/env python3
"""卒論の図：先頭から取り出す方式との違い。

行 = 画像，列 = 入力画像 | 提案手法の n = 32 | その先頭 16 本 | n = 16 で最適化したスケッチ（乱数 0）。
先頭 16 本の列では，取り除かれる 17〜32 本目を薄い灰色で描く（config の dropped_color。null なら描かない）。

- 並びの順：final_svg.svg の線の順。最適化の後に sort_final_sketch（sketch_utils.sort_by_contour_and_attn）で
  並べ替えた順で，SwiftSketch の教師データ（svg_32s）と同じ順（元の SwiftSketch は先頭 n 本を取り出す，
  SwiftSketch/generate.py の条件 (i)）。run の config.npy で sort_final_sketch が 1 であることを確かめる。
- 線は SVG に書かれたまま（stroke-width 5.0，512^2）。

既存の出力は読むだけ。GPU は使わない。

使い方:
    python tools/make_thesis_fig_prefix.py paper/configs/thesis_fig_prefix.yaml
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, class_of, esc, export, png_data_uri, resolve  # noqa: E402
from make_thesis_fig_init import load_config  # noqa: E402

PATH_RE = re.compile(r"<path\b[^>]*/>")


def strokes(svg: Path) -> list[str]:
    paths = PATH_RE.findall(svg.read_text(encoding="utf-8"))
    if not paths:
        raise ValueError(f"線がない: {svg}")
    return paths


def recolor(path: str, color: str) -> str:
    return re.sub(r'stroke="[^"]*"', f'stroke="{color}"', path, count=1)


def build(cfg: dict) -> tuple[str, list[str]]:
    canvas = cfg.get("canvas", 512)
    root = cfg["root"]
    k = cfg["prefix"]
    cell = cfg["cell_mm"] * MM
    gap = cfg["gap_mm"] * MM
    ggap = cfg["group_gap_mm"] * MM
    rgap = cfg["row_gap_mm"] * MM
    font, mfont, fs = cfg["font_family"], cfg["math_font"], cfg["font_size_pt"]
    dropped = cfg.get("dropped_color")

    xs = [0.0]
    x = cell + ggap
    for j in range(3):
        xs.append(x)
        x += cell + (gap if j < 2 else 0)
    total_w = x
    body_h = len(cfg["images"]) * cell + (len(cfg["images"]) - 1) * rgap
    header_h = fs * 1.5 * 2
    note_h = fs * 1.6 if dropped else 0.0
    total_h = body_h + header_h + note_h

    out = [f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w:.3f}pt" height="{total_h:.3f}pt" '
           f'viewBox="0 0 {total_w:.3f} {total_h:.3f}">',
           f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>']
    used: list[str] = []
    for r, image in enumerate(cfg["images"]):
        cls = class_of(image)
        y = r * (cell + rgap)
        p_in = resolve(cfg["input_image"], root=root, image=image, cls=cls)
        uri, _, _ = png_data_uri(p_in, canvas)
        cells = [f'<image x="0" y="0" width="{canvas}" height="{canvas}" xlink:href="{uri}" preserveAspectRatio="none"/>']
        used.append(str(p_in))
        svgs = {}
        for n in (cfg["n_full"], cfg["n_short"]):
            p = resolve(cfg["svg"], root=root, image=image, cls=cls, n=n, seed=cfg["seed"])
            c = load_config(p.parent)
            if int(c.get("sort_final_sketch", 0)) != 1:
                raise ValueError(f"sort_final_sketch が 1 でない: {p.parent}")
            svgs[n] = strokes(p)
            if len(svgs[n]) != n:
                raise ValueError(f"{p}: {len(svgs[n])} 本（{n} 本のはず）")
            used.append(str(p))
        full, short = svgs[cfg["n_full"]], svgs[cfg["n_short"]]
        white = f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="white"/>'
        cells.append(white + "".join(full))
        rest = "".join(recolor(s, dropped) for s in full[k:]) if dropped else ""
        cells.append(white + rest + "".join(full[:k]))
        cells.append(white + "".join(short))
        for cx, inner in zip(xs, cells):
            out.append(f'<svg x="{cx:.3f}" y="{y:.3f}" width="{cell:.3f}" height="{cell:.3f}" '
                       f'viewBox="0 0 {canvas} {canvas}" preserveAspectRatio="xMidYMid slice" overflow="hidden">'
                       f'{inner}</svg>')
            out.append(f'<rect x="{cx + 0.15:.3f}" y="{y + 0.15:.3f}" width="{cell - 0.3:.3f}" height="{cell - 0.3:.3f}" '
                       f'fill="none" stroke="#b0b0b0" stroke-width="0.3"/>')

    # 見出し（画像の下）：上の段 = 各列，下の段 = 手法名（3 列にまたがる）
    t = f'font-family="{font}" font-size="{fs}" fill="black"'
    tm = f'font-family="{mfont}" font-size="{fs}" fill="black"'
    y2 = body_h + fs * 1.15
    y1 = body_h + fs * 1.5 + fs * 1.15
    out.append(f'<text x="{cell / 2:.3f}" y="{(y1 + y2) / 2:.3f}" {t} text-anchor="middle">'
               f'{esc(cfg.get("input_label", "入力画像"))}</text>')

    def n_eq(xc, n, after=""):
        # 斜体の n と「= 32」（第 4 章の図と同じ組み方）。after は続く日本語
        w_after = len(after) * fs
        x0 = xc - w_after / 2
        out.append(f'<text x="{x0 - 0.95 * fs:.3f}" y="{y2:.3f}" {tm} text-anchor="end" font-style="italic">n</text>')
        out.append(f'<text x="{x0 - 0.7 * fs:.3f}" y="{y2:.3f}" {tm} text-anchor="start">= {n}</text>')
        if after:
            out.append(f'<text x="{x0 + 1.55 * fs:.3f}" y="{y2:.3f}" {t} text-anchor="start">{esc(after)}</text>')

    n_eq(xs[1] + cell / 2, cfg["n_full"])
    n_eq(xs[2] + cell / 2, cfg["n_full"], cfg["prefix_label"])
    n_eq(xs[3] + cell / 2, cfg["n_short"], cfg.get("short_label", ""))
    gx0, gx1 = xs[1], xs[3] + cell
    ly = y2 + fs * 0.35
    out.append(f'<line x1="{gx0 + 1:.3f}" y1="{ly:.3f}" x2="{gx1 - 1:.3f}" y2="{ly:.3f}" stroke="black" stroke-width="0.4"/>')
    out.append(f'<text x="{(gx0 + gx1) / 2:.3f}" y="{y1:.3f}" {t} text-anchor="middle">{esc(cfg["method_label"])}</text>')
    if dropped:
        yn = body_h + header_h + fs * 1.2
        sw = 1.6 * fs
        out.append(f'<line x1="{gx0 + 1:.3f}" y1="{yn - fs * 0.35:.3f}" x2="{gx0 + 1 + sw:.3f}" y2="{yn - fs * 0.35:.3f}" '
                   f'stroke="{dropped}" stroke-width="1.6" stroke-linecap="round"/>')
        out.append(f'<text x="{gx0 + 1 + sw + fs * 0.4:.3f}" y="{yn:.3f}" font-family="{font}" '
                   f'font-size="{cfg["small_font_pt"]}" fill="black">{esc(cfg["dropped_label"])}</text>')
    out.append("</svg>")
    return "\n".join(out), used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["output"])
    if out.exists():
        raise SystemExit(f"既にある: {out}（上書きしない）")
    svg, used = build(cfg)
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(used) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
