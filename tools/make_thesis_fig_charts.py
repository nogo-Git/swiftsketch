#!/usr/bin/env python3
"""卒論のグラフ 2 つ（ほかの図と同じく SVG を手で組み，cairosvg で PDF にする）。

recog   : Seen の 6 クラス × n = 16・24・32 の Recognition の差（提案手法 − ControlSketch，乱数 0，各クラス 100 枚）の棒グラフ。
          値は outputs/seen_unseen_large/seen_recognition_v2_cs_n16_24_32.md の「12/12 21:47 の per_image.csv」の表
          （差・標準誤差・両側 Wilcoxon の p）。ひげは ±標準誤差，p < 0.05 の棒に「*」。
          公開版 SwiftSketch の学習クラス（cat・dog・fish）を左に，それ以外を右に置き，背景で分ける。
metrics : 主表（outputs/main_v2/summary/main_table.csv，評価画像 50 枚，乱数 3 つの平均 ± 標本標準偏差）の
          ControlSketch と提案手法の F4・外形の再現率・構成要素の再現率・Recognition を n = 16・24・32 に対して描く。

既存の出力は読むだけ。GPU は使わない。

使い方:
    python tools/make_thesis_fig_charts.py paper/configs/thesis_fig_charts.yaml recog
    python tools/make_thesis_fig_charts.py paper/configs/thesis_fig_charts.yaml metrics
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, esc, export  # noqa: E402


class Svg:
    def __init__(self, cfg: dict):
        self.out: list[str] = []
        self.font, self.mfont = cfg["font_family"], cfg["math_font"]
        self.fs, self.sfs = cfg["font_size_pt"], cfg["small_font_pt"]

    def text(self, x, y, s, size=None, anchor="middle", color="black", rotate=None, font=None, italic=False):
        tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        it = ' font-style="italic"' if italic else ""
        self.out.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{font or self.font}" font-size="{size or self.fs}" '
                        f'fill="{color}" text-anchor="{anchor}"{tr}{it}>{esc(s)}</text>')

    def n_eq(self, x, y, n, size=None):
        fs = size or self.sfs
        self.out.append(f'<text x="{x - 0.95 * fs:.2f}" y="{y:.2f}" font-family="{self.mfont}" font-size="{fs}" '
                        f'text-anchor="end" font-style="italic">n</text>')
        self.out.append(f'<text x="{x - 0.7 * fs:.2f}" y="{y:.2f}" font-family="{self.mfont}" font-size="{fs}" '
                        f'text-anchor="start">= {n}</text>')

    def line(self, x1, y1, x2, y2, color="black", w=0.4, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
                        f'stroke-width="{w}"{d}/>')

    def rect(self, x, y, w, h, fill, stroke="none", sw=0.0):
        self.out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" '
                        f'stroke="{stroke}" stroke-width="{sw}"/>')

    def marker(self, x, y, kind, color, size=2.0):
        if kind == "square":
            self.rect(x - size, y - size, 2 * size, 2 * size, color)
        else:
            self.out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size:.2f}" fill="white" stroke="{color}" '
                            f'stroke-width="0.8"/>')

    def wrap(self, w, h) -> str:
        return "\n".join([f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{w:.3f}pt" height="{h:.3f}pt" '
                          f'viewBox="0 0 {w:.3f} {h:.3f}">', f'<rect width="{w:.3f}" height="{h:.3f}" fill="white"/>',
                          *self.out, "</svg>"])


def fmt_tick(v: float, step: float) -> str:
    v = round(v / step) * step
    if abs(v) < step * 1e-6:
        v = 0.0
    digits = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    s = f"{v:.{digits}f}"
    return s.replace("-", "−") if v < 0 else s


# ---------------------------------------------------------------- recog
def read_recog(path: Path, section: str) -> dict:
    """{(class, n): (diff, se, p)}"""
    text = path.read_text(encoding="utf-8")
    start = text.index(section)
    out = {}
    for line in text[start:].splitlines()[1:]:
        if line.startswith("## "):
            break
        m = re.match(r"\| (\w+) \| (\d+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([+-][\d.]+) \| ([\d.]+) \| ([\deE.+-]+) \|", line)
        if m:
            out[(m[1], int(m[2]))] = (float(m[6]), float(m[7]), float(m[8]))
    return out


def recog(cfg: dict) -> tuple[str, list[str]]:
    c = cfg["recog"]
    src = Path(c["source"])
    vals = read_recog(src, c["section"])
    groups = c["groups"]  # [{label, classes: [[cls, 日本語], ...]}]
    ns = c["n_list"]
    for g in groups:
        for cls, _ in g["classes"]:
            for n in ns:
                if (cls, n) not in vals:
                    raise SystemExit(f"{src}: {cls} n={n} が見つからない")
    s = Svg(cfg)
    fs, sfs = s.fs, s.sfs
    W = c["width_mm"] * MM
    H = c["height_mm"] * MM
    left, right, top, bottom = 34.0, 4.0, 3.4 * fs + 3.0, 2.8 * fs
    pw, ph = W - left - right, H - top - bottom
    ymin, ymax, step = c["y_min"], c["y_max"], c["y_step"]
    Y = lambda v: top + (ymax - v) / (ymax - ymin) * ph  # noqa: E731
    ncls = sum(len(g["classes"]) for g in groups)
    ggap = c["group_gap"]  # クラス 1 つ分の幅に対する群の間の比
    slot = pw / (ncls + ggap * (len(groups) - 1))
    bw = slot * 0.78 / len(ns)
    # 背景と群の見出し
    x = left
    xs = {}
    for gi, g in enumerate(groups):
        gw = slot * len(g["classes"])
        if g.get("shade"):
            s.rect(x, top, gw, ph, g["shade"])
        s.text(x + gw / 2, top - 0.6 * fs - 2.0, g["label"], size=sfs)
        for ci, (cls, ja) in enumerate(g["classes"]):
            xs[cls] = x + ci * slot
            s.text(x + ci * slot + slot / 2, top + ph + 1.25 * fs, ja, size=fs)
        x += gw + slot * ggap
    # 軸と目盛り
    v = math.ceil(ymin / step - 1e-9) * step
    while v <= ymax + 1e-9:
        y = Y(v)
        s.line(left, y, left + pw, y, "#d9d9d9" if abs(v) > 1e-9 else "black", 0.3 if abs(v) > 1e-9 else 0.5)
        s.text(left - 2.5, y + sfs * 0.35, fmt_tick(v, step), size=sfs, anchor="end", font=s.mfont)
        v += step
    s.line(left, top, left, top + ph, "black", 0.4)
    s.text(9.0, top + ph / 2, c["y_label"], size=sfs, rotate=-90)
    # 棒
    used = []
    for cls in xs:
        for j, n in enumerate(ns):
            d, se, p = vals[(cls, n)]
            used.append(f"{cls} n={n}: 差 {d:+.3f}、標準誤差 {se:.3f}、p {p:.2g}")
            bx = xs[cls] + slot * 0.11 + j * bw
            y0, y1 = Y(0), Y(d)
            s.rect(bx, min(y0, y1), bw * 0.92, abs(y1 - y0), c["colors"][j])
            cx = bx + bw * 0.46
            s.line(cx, Y(d - se), cx, Y(d + se), "black", 0.4)
            for e in (d - se, d + se):
                s.line(cx - bw * 0.18, Y(e), cx + bw * 0.18, Y(e), "black", 0.4)
            if p < c["alpha"]:
                ty = Y(d + se) - 1.2 if d >= 0 else Y(d - se) + sfs * 0.95
                s.text(cx, ty, "*", size=fs, font=s.mfont)
    # 凡例
    lx = left + pw
    for j, n in reversed(list(enumerate(ns))):
        lx -= 30.0
        s.rect(lx, 1.5, 6.0, 5.0, c["colors"][j])
        s.n_eq(lx + 18.0, 6.3, n)
    s.text(lx - 6.0, 6.3, c["legend_star"], size=sfs, anchor="end")
    return s.wrap(W, H), [str(src), c["section"], *used]


# ---------------------------------------------------------------- metrics
def metrics(cfg: dict) -> tuple[str, list[str]]:
    c = cfg["metrics"]
    src = Path(c["source"])
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    get = {(int(r["n"]), r["metric"], r["method"]): (float(r["mean"]), float(r["sd"])) for r in rows}
    ns = c["n_list"]
    s = Svg(cfg)
    fs, sfs = s.fs, s.sfs
    W = c["width_mm"] * MM
    H = c["height_mm"] * MM
    k = len(c["panels"])
    top, bottom, gapx, left0 = 3.0 * fs + 6.0, 2.4 * fs, 17.0, 18.0
    pw = (W - left0 - gapx * (k - 1) - 4.0) / k
    ph = H - top - bottom
    used = []
    for i, pan in enumerate(c["panels"]):
        x0 = left0 + i * (pw + gapx)
        ymin, ymax, step = pan["y_min"], pan["y_max"], pan["y_step"]
        Y = lambda v: top + (ymax - v) / (ymax - ymin) * ph  # noqa: E731
        X = lambda n: x0 + pw * (0.12 + 0.76 * (ns.index(n)) / (len(ns) - 1))  # noqa: E731
        v = math.ceil(ymin / step - 1e-9) * step
        while v <= ymax + 1e-9:
            s.line(x0, Y(v), x0 + pw, Y(v), "#e3e3e3", 0.3)
            s.text(x0 - 2.0, Y(v) + sfs * 0.35, fmt_tick(v, step), size=sfs, anchor="end", font=s.mfont)
            v += step
        s.line(x0, top, x0, top + ph, "black", 0.4)
        s.line(x0, top + ph, x0 + pw, top + ph, "black", 0.4)
        for n in ns:
            s.line(X(n), top + ph, X(n), top + ph + 1.5, "black", 0.4)
            s.text(X(n), top + ph + 1.2 * fs, str(n), size=sfs, font=s.mfont)
        s.text(x0 + pw / 2, top + ph + 2.25 * fs, "", size=sfs)
        s.out.append(f'<text x="{x0 + pw / 2:.2f}" y="{top + ph + 2.3 * fs:.2f}" font-family="{s.mfont}" '
                     f'font-size="{sfs}" text-anchor="middle" font-style="italic">n</text>')
        s.text(x0 + pw / 2, top - 0.7 * fs, pan["label"], size=fs)
        for m in c["methods"]:
            pts = [(X(n), *get[(n, pan["metric"], m["key"])]) for n in ns]
            s.out.append('<polyline points="' + " ".join(f"{x:.2f},{Y(mu):.2f}" for x, mu, _ in pts) +
                         f'" fill="none" stroke="{m["color"]}" stroke-width="0.9"' +
                         (f' stroke-dasharray="{m["dash"]}"' if m.get("dash") else "") + "/>")
            for (x, mu, sd), n in zip(pts, ns):
                if sd > 0:
                    s.line(x, Y(mu - sd), x, Y(mu + sd), m["color"], 0.5)
                s.marker(x, Y(mu), m["marker"], m["color"], 1.7)
                used.append(f"{pan['metric']} {m['key']} n={n}: {mu:.4f} ± {sd:.4f}")
    # 凡例（上）
    lx = left0
    for m in c["methods"]:
        s.line(lx, 6.0, lx + 14.0, 6.0, m["color"], 0.9, m.get("dash"))
        s.marker(lx + 7.0, 6.0, m["marker"], m["color"], 1.7)
        s.text(lx + 17.0, 6.0 + sfs * 0.35, m["label"], size=sfs, anchor="start")
        lx += 17.0 + len(m["label"]) * sfs * 0.75 + 14.0
    s.text(W - 4.0, 6.0 + sfs * 0.35, c["note"], size=sfs, anchor="end")
    return s.wrap(W, H), [str(src), *used]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("which", choices=["recog", "metrics"])
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or cfg[args.which]["output"])
    if out.exists():
        raise SystemExit(f"既にある: {out}（上書きしない）")
    svg, used = (recog if args.which == "recog" else metrics)(cfg)
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(used) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
