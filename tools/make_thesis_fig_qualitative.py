#!/usr/bin/env python3
"""卒論 4.3.1 節の定性比較の図。

行 = 画像，列 = 入力画像 | ControlSketch の n = 32, 24, 16 | 提案手法（V2）の n = 32, 24, 16。
config の zooms にある画像は，各セルに拡大の枠（正方形）を描き，そのすぐ下に
同じ列の枠の中を拡大した行を 1 行足す。枠が画像の外にかかる場合（画像の端に沿う線を
見せるため），拡大の行では画像の外を薄い灰色で塗り，画像の端を灰色の破線で示す。

SVG はベクタのまま 1 枚の SVG に合成し，PDF（本文用）・PNG（確認用）・SVG に出す。
線幅は SVG に書かれた値（stroke-width 5.0，512^2）をそのまま使う。
読み込み・合成の部品は paper/scripts/make_qualitative_v3.py のものを使う（そのファイルは変えない）。
既存の出力は読むだけ。GPU は使わない。

使い方:
    python tools/make_thesis_fig_qualitative.py paper/configs/thesis_fig_qualitative.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "scripts"))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, class_of, esc, export, load_sketch_svg, png_data_uri, resolve  # noqa: E402


def cell_inner(cfg: dict, image: str, key: str, n: int | None, uid: int) -> tuple[str, Path]:
    """セルの中身（512^2 のキャンバス座標）と元のファイルのパス。"""
    canvas = cfg.get("canvas", 512)
    root = cfg.get("root", "")
    if key == "input":
        p = resolve(cfg["input_image"], root=root, image=image, cls=class_of(image))
        uri, _, _ = png_data_uri(p, canvas)
        return (f'<image x="0" y="0" width="{canvas}" height="{canvas}" xlink:href="{uri}" '
                f'preserveAspectRatio="none"/>'), p
    m = next(mm for mm in cfg["methods"] if mm["key"] == key)
    p = resolve(m["svg"], root=root, image=image, cls=class_of(image), n=n, seed=m.get("seed", 0))
    body, vb = load_sketch_svg(p, f"c{uid}_")
    if vb != (0.0, 0.0, float(canvas), float(canvas)):
        raise ValueError(f"512x512 でない SVG: {p} {vb}")
    return f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="white"/><g>{body}</g>', p


def build(cfg: dict) -> tuple[str, list[str]]:
    canvas = cfg.get("canvas", 512)
    n_list = cfg["n_list"]
    methods = cfg["methods"]
    cell = cfg.get("cell_mm", 21.0) * MM
    gap = cfg.get("gap_mm", 0.8) * MM
    ggap = cfg.get("group_gap_mm", 2.5) * MM
    rgap = cfg.get("row_gap_mm", 0.8) * MM
    zgap = cfg.get("zoom_gap_mm", 0.5) * MM
    font = cfg.get("font_family", "Noto Sans CJK JP")
    mfont = cfg.get("math_font", "Liberation Serif")
    fs = cfg.get("font_size_pt", 8.0)
    zs = cfg.get("zoom_style", {"color": "#1f77b4", "width_pt": 0.6})
    zooms = cfg.get("zooms") or {}
    unit = cell / canvas  # キャンバスの 1 px あたりの pt

    cols: list[tuple[str, int | None, float]] = [("input", None, 0.0)]
    x = cell
    for m in methods:
        x += ggap
        for j, n in enumerate(n_list):
            if j:
                x += gap
            cols.append((m["key"], n, x))
            x += cell
    total_w = x

    # 行の並び（画像の行と拡大の行）
    rows: list[tuple[str, bool, float]] = []
    y = 0.0
    for i, image in enumerate(cfg["images"]):
        if i:
            y += rgap
        rows.append((image, False, y))
        y += cell
        if image in zooms:
            y += zgap
            rows.append((image, True, y))
            y += cell
    body_h = y
    header_h = fs * 1.5 * 2
    total_h = body_h + header_h

    out = [f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w:.3f}pt" height="{total_h:.3f}pt" '
           f'viewBox="0 0 {total_w:.3f} {total_h:.3f}">',
           f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>']
    used: list[str] = []
    uid = 0
    for image, is_zoom, ry in rows:
        z = zooms.get(image)
        for key, n, cx in cols:
            uid += 1
            inner, p = cell_inner(cfg, image, key, n, uid)
            if not is_zoom:
                used.append(str(p))
            if is_zoom:
                vb = f'{z["x"]} {z["y"]} {z["size"]} {z["size"]}'
                zu = unit * canvas / z["size"]  # 拡大の行の 1 px あたりの pt
                if z["x"] < 0 or z["y"] < 0 or z["x"] + z["size"] > canvas or z["y"] + z["size"] > canvas:
                    # 枠がキャンバスの外にかかる場合は，キャンバス（画像）の端を灰色の破線で示す
                    inner = (f'<rect x="{z["x"]}" y="{z["y"]}" width="{z["size"]}" height="{z["size"]}" '
                             f'fill="#ececec"/>' + inner +
                             f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="none" stroke="#707070" '
                             f'stroke-width="{0.4 / zu:.2f}" stroke-dasharray="{1.5 / zu:.2f} {1.0 / zu:.2f}"/>')
            else:
                vb = f"0 0 {canvas} {canvas}"
                if z:  # 拡大の枠（キャンバスの中に収まる部分）
                    w = zs["width_pt"] / unit
                    x0, y0 = max(z["x"], 0), max(z["y"], 0)
                    x1, y1 = min(z["x"] + z["size"], canvas), min(z["y"] + z["size"], canvas)
                    inner += (f'<rect x="{x0 + w / 2:.2f}" y="{y0 + w / 2:.2f}" '
                              f'width="{x1 - x0 - w:.2f}" height="{y1 - y0 - w:.2f}" fill="none" '
                              f'stroke="{zs["color"]}" stroke-width="{w:.2f}"/>')
            out.append(f'<svg x="{cx:.3f}" y="{ry:.3f}" width="{cell:.3f}" height="{cell:.3f}" viewBox="{vb}" '
                       f'preserveAspectRatio="xMidYMid slice" overflow="hidden">{inner}</svg>')
            color, width = (zs["color"], zs["width_pt"]) if is_zoom else ("#b0b0b0", 0.3)
            out.append(f'<rect x="{cx + width / 2:.3f}" y="{ry + width / 2:.3f}" width="{cell - width:.3f}" '
                       f'height="{cell - width:.3f}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    # 見出し（画像の下。n の段が上，手法名の段が下）
    t = f'font-family="{font}" font-size="{fs}" fill="black"'
    tm = f'font-family="{mfont}" font-size="{fs}" fill="black"'
    y2 = body_h + fs * 1.15
    y1 = body_h + fs * 1.5 + fs * 1.15
    out.append(f'<text x="{cell / 2:.3f}" y="{(y1 + y2) / 2:.3f}" {t} text-anchor="middle">'
               f'{esc(cfg.get("input_label", "入力画像"))}</text>')
    for m in methods:
        xs = [c[2] for c in cols if c[0] == m["key"]]
        gx0, gx1 = xs[0], xs[-1] + cell
        out.append(f'<text x="{(gx0 + gx1) / 2:.3f}" y="{y1:.3f}" {t} text-anchor="middle">{esc(m["label"])}</text>')
        ly = y2 + fs * 0.35
        out.append(f'<line x1="{gx0 + 1:.3f}" y1="{ly:.3f}" x2="{gx1 - 1:.3f}" y2="{ly:.3f}" '
                   f'stroke="black" stroke-width="0.4"/>')
        for key, n, cx in cols:
            if key != m["key"]:
                continue
            xc = cx + cell / 2
            out.append(f'<text x="{xc - 0.95 * fs:.3f}" y="{y2:.3f}" {tm} text-anchor="end" font-style="italic">n</text>')
            out.append(f'<text x="{xc - 0.7 * fs:.3f}" y="{y2:.3f}" {tm} text-anchor="start">= {n}</text>')
    out.append("</svg>")
    return "\n".join(out), used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    svg, used = build(cfg)
    out = Path(cfg["output"])
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(used) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
