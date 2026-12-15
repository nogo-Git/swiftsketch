#!/usr/bin/env python3
"""卒論 4.5 節の初期配置の比較の図。

行 = 画像，列 = 入力画像 | ＋幾何の初期配置・最適化後 | 提案手法（V2）の初期配置・最適化後（乱数 0，n = 16）。
＋幾何の点のような線（曲線の長さ < 5 px）を赤で描き，破線の丸で囲む。初期配置の列でも同じ線を赤にする。
init_underlay_opacity があれば，初期配置のセルに入力画像をその不透明度で薄く敷く。

- 最適化後：final_svg.svg をそのまま使う（元の座標系）。
- 初期配置：svg_logs/svg_iter0.svg を最適化の座標系から元の座標系へ変換する
  （object_sketching.py の increase_object_size と同じ式。config.npy の scale_w・scale_h・
  original_center_x・original_center_y。再配置していない画像はそのまま）。
- 線の番号：final_svg.svg は並べ替えてある（sort_final_sketch）ので，番号は svg_iter2000.svg で取る。
  変換した svg_iter2000.svg の各線が final_svg.svg のどれかの線と一致すること（0.01 px 以内）を確かめる。

既存の出力は読むだけ。GPU は使わない。

使い方:
    python tools/make_thesis_fig_init.py paper/configs/thesis_fig_init.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
from check_main_v2 import paths_of, sample_cubic  # noqa: E402
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, class_of, esc, export, load_sketch_svg, png_data_uri  # noqa: E402


def load_config(run: Path) -> dict:
    c = np.load(run / "config.npy", allow_pickle=True).item()
    return c if isinstance(c, dict) else vars(c)


def to_original(paths: list[np.ndarray], c: dict, canvas: int) -> list[np.ndarray]:
    """最適化の座標系 → 元の座標系（increase_object_size と同じ）。"""
    if "scale_w" not in c:
        return [p.copy() for p in paths]
    out = []
    for p in paths:
        q = p.copy()
        q[:, 0] = (q[:, 0] - canvas / 2) / c["scale_w"] + c["original_center_x"] * canvas
        q[:, 1] = (q[:, 1] - canvas / 2) / c["scale_h"] + c["original_center_y"] * canvas
        out.append(q)
    return out


def length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(sample_cubic(p), axis=0), axis=1).sum())


def path_d(p: np.ndarray) -> str:
    d = f"M {p[0, 0]:.4f} {p[0, 1]:.4f}"
    for j in range(1, len(p), 3):
        d += " C " + " ".join(f"{x:.4f} {y:.4f}" for x, y in p[j:j + 3])
    return d


def stroke(p: np.ndarray, color: str) -> str:
    # final_svg.svg と同じ属性（stroke-width 5.0，丸い端と角）
    return (f'<path d="{path_d(p)}" stroke-width="5.0" fill="none" stroke="{color}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


def circle(p: np.ndarray, style: dict, unit: float) -> str:
    pts = sample_cubic(p)
    lo, hi = pts.min(0), pts.max(0)
    cx, cy = (lo + hi) / 2
    r = float(np.linalg.norm(hi - lo)) / 2 + 2.5 + style["circle_pad_px"]
    dash = " ".join(f"{d / unit:.2f}" for d in style["dash_pt"])
    return (f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="none" stroke="{style["color"]}" '
            f'stroke-width="{style["circle_width_pt"] / unit:.2f}" stroke-dasharray="{dash}"/>')


def build(cfg: dict) -> tuple[str, list[str]]:
    canvas = cfg.get("canvas", 512)
    cell = cfg["cell_mm"] * MM
    gap, ggap, rgap = cfg["gap_mm"] * MM, cfg["group_gap_mm"] * MM, cfg["row_gap_mm"] * MM
    fs = cfg["font_size_pt"]
    font = cfg["font_family"]
    style = cfg["mark_style"]
    unit = cell / canvas
    methods = cfg["methods"]

    cols: list[tuple[str, str | None, float]] = [("input", None, 0.0)]
    x = cell
    for m in methods:
        x += ggap
        for j, stage in enumerate(("init", "final")):
            if j:
                x += gap
            cols.append((m["tag"], stage, x))
            x += cell
    total_w = x
    images = cfg["images"]
    body_h = len(images) * cell + (len(images) - 1) * rgap
    total_h = body_h + fs * 1.5 * 2

    out = [f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w:.3f}pt" height="{total_h:.3f}pt" '
           f'viewBox="0 0 {total_w:.3f} {total_h:.3f}">',
           f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>']
    log: list[str] = []
    uid = 0
    for r, image in enumerate(images):
        y = r * (cell + rgap)
        cls = class_of(image)
        runs = {m["tag"]: Path(cfg["run"].format(root=cfg["root"], tag=m["tag"], cls=cls, image=image)) for m in methods}
        for tag, stage, cx in cols:
            uid += 1
            if tag == "input":
                p = runs[methods[0]["tag"]] / "input.png"
                uri, _, _ = png_data_uri(p, canvas)
                inner = (f'<image x="0" y="0" width="{canvas}" height="{canvas}" xlink:href="{uri}" '
                         f'preserveAspectRatio="none"/>')
                log.append(f"{image}\tinput\t{p}")
            else:
                run = runs[tag]
                m = next(mm for mm in methods if mm["tag"] == tag)
                c = load_config(run)
                P0 = to_original(paths_of(run / "svg_logs" / "svg_iter0.svg"), c, canvas)
                P1 = to_original(paths_of(run / "svg_logs" / "svg_iter2000.svg"), c, canvas)
                final = paths_of(run / "final_svg.svg")
                err = max(min((np.abs(a - b).max() if a.shape == b.shape else np.inf) for b in final) for a in P1)
                if len(P1) != len(final) or err > 0.01:
                    raise ValueError(f"svg_iter2000 と final_svg が一致しない: {run} (err {err})")
                dots = [i for i, p in enumerate(P1) if length(p) < cfg["short_px"]] if m["mark"] else []
                inner = f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="white"/>'
                if stage == "init":
                    if cfg.get("init_underlay_opacity"):  # 線の位置が分かるよう入力画像を薄く敷く
                        uri, _, _ = png_data_uri(run / "input.png", canvas)
                        inner += (f'<image x="0" y="0" width="{canvas}" height="{canvas}" xlink:href="{uri}" '
                                  f'preserveAspectRatio="none" opacity="{cfg["init_underlay_opacity"]}"/>')
                    inner += "".join(stroke(p, "black") for i, p in enumerate(P0) if i not in dots)
                    inner += "".join(stroke(P0[i], style["color"]) for i in dots)
                    inner += "".join(circle(P0[i], style, unit) for i in dots)
                    log.append(f"{image}\t{tag}\tinit\t{run / 'svg_logs' / 'svg_iter0.svg'}")
                else:
                    body, vb = load_sketch_svg(run / "final_svg.svg", f"c{uid}_")
                    inner += f"<g>{body}</g>"
                    inner += "".join(stroke(P1[i], style["color"]) for i in dots)
                    inner += "".join(circle(P1[i], style, unit) for i in dots)
                    log.append(f"{image}\t{tag}\tfinal\t{run / 'final_svg.svg'}\tmax_err_iter2000_vs_final={err:.5f}px")
                for i in dots:
                    log.append(f"{image}\t{tag}\t{stage}\tdot_stroke={i}\tlength_init={length(P0[i]):.1f}px"
                               f"\tlength_final={length(P1[i]):.2f}px\tcenter_final=({P1[i][:, 0].mean():.0f},"
                               f"{P1[i][:, 1].mean():.0f})")
            out.append(f'<svg x="{cx:.3f}" y="{y:.3f}" width="{cell:.3f}" height="{cell:.3f}" '
                       f'viewBox="0 0 {canvas} {canvas}" overflow="hidden">{inner}</svg>')
            out.append(f'<rect x="{cx + 0.15:.3f}" y="{y + 0.15:.3f}" width="{cell - 0.3:.3f}" '
                       f'height="{cell - 0.3:.3f}" fill="none" stroke="#b0b0b0" stroke-width="0.3"/>')

    t = f'font-family="{font}" font-size="{fs}" fill="black" text-anchor="middle"'
    y2 = body_h + fs * 1.15
    y1 = body_h + fs * 1.5 + fs * 1.15
    out.append(f'<text x="{cell / 2:.3f}" y="{(y1 + y2) / 2:.3f}" {t}>{esc(cfg["input_label"])}</text>')
    for m in methods:
        xs = [c[2] for c in cols if c[0] == m["tag"]]
        gx0, gx1 = xs[0], xs[-1] + cell
        out.append(f'<text x="{(gx0 + gx1) / 2:.3f}" y="{y1:.3f}" {t}>{esc(m["label"])}</text>')
        ly = y2 + fs * 0.35
        out.append(f'<line x1="{gx0 + 1:.3f}" y1="{ly:.3f}" x2="{gx1 - 1:.3f}" y2="{ly:.3f}" '
                   f'stroke="black" stroke-width="0.4"/>')
        for (tag, stage, cx), label in zip([c for c in cols if c[0] == m["tag"]], cfg["stage_labels"]):
            out.append(f'<text x="{cx + cell / 2:.3f}" y="{y2:.3f}" {t}>{esc(label)}</text>')
    out.append("</svg>")
    return "\n".join(out), log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    svg, log = build(cfg)
    out = Path(cfg["output"])
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
