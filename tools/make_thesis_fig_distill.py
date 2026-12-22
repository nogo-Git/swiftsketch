#!/usr/bin/env python3
"""卒論 第 5 章：蒸留のネットワーク図（学習時と生成時）。

内容はコードで確かめたもの（vault の SwiftSketch/概要と比較の設計.md「n の入り方（11/18 にコードで確認）」）：
- 本数 n の埋め込み：SwiftSketch/ncond/model_n.py:25-40。0 初期化の表 embed_n（n = 16・24・32）を拡散時刻 t の埋め込みに足す
- その和は 196 個の画像パッチの埋め込み（CLIP の中間層の特徴）に足され，Transformer デコーダ各層の
  クロスアテンションの K・V（memory）としてだけ使われる（SwiftSketch_model.py:118）。線のトークンには直接入らない
- 精製ネットワーク：同じ構造（model_n.create_model）で t = 0。n も同じ入れ方（SwiftSketch/ncond/train_refine_n.py）。
  学習の入力は学習画像に対する拡散モデルの生成，正解は教師スケッチ
- 拡散モデルの損失：公開の args.json（save/sketch-diffusion/args.json）の l1_points_weight 1.0・lpips_weight 0.2
- 精製の損失：LPIPS（描画した出力と教師）＋ Chamfer 距離（SwiftSketch/autoimp/train_refine_chamfer.py：
  出力と教師の曲線上の点の双方向の距離。教師側の点は，構成要素（SAM 3 のマスク）の輪郭から 4 px 以内の点と
  それ以外に分けて平均）
- 生成：ガウスノイズの n 本から 50 段（args.json の diffusion_steps）で復元し，精製ネットワークをかける

図は箱と矢印だけ（数値の出力は使わない）。GPU は使わない。

使い方:
    python tools/make_thesis_fig_distill.py paper/configs/thesis_fig_distill.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, esc, export  # noqa: E402


class D:
    def __init__(self, cfg):
        self.cfg = cfg
        self.font, self.mfont = cfg["font_family"], cfg["math_font"]
        self.fs, self.sfs = cfg["font_size_pt"], cfg["small_font_pt"]
        self.out: list[str] = []

    def _rich(self, x, y, s, size, anchor, color, weight=None):
        """「n」「t」だけを斜体の欧文にする 1 行のテキスト（cairosvg は tspan の送りが不正確なので文字ごとに分けない：
        斜体にする文字を {n} {t} と書き，前後を別の text 要素で並べる）"""
        parts = []
        i = 0
        while i < len(s):
            if s[i] == "{" and s.find("}", i) > i:
                j = s.find("}", i)
                parts.append((s[i + 1:j], True))
                i = j + 1
            else:
                j = s.find("{", i)
                j = len(s) if j < 0 else j
                parts.append((s[i:j], False))
                i = j
        # 幅の見積もり（全角 = size，半角 = 0.55 size）
        def width(t, it):
            return sum(size * (0.45 if it else (1.0 if ord(ch) > 0x2000 else 0.55)) for ch in t)
        total = sum(width(t, it) for t, it in parts)
        x0 = x - total / 2 if anchor == "middle" else (x - total if anchor == "end" else x)
        w = f' font-weight="{weight}"' if weight else ""
        for t, it in parts:
            if not t:
                continue
            font = self.mfont if it else self.font
            sty = ' font-style="italic"' if it else ""
            self.out.append(f'<text x="{x0:.2f}" y="{y:.2f}" font-family="{font}" font-size="{size}" fill="{color}" '
                            f'text-anchor="start"{sty}{w} xml:space="preserve">{esc(t)}</text>')
            x0 += width(t, it)

    def text(self, x, y, s, size=None, anchor="middle", color="black", weight=None):
        self._rich(x * MM, y * MM, s, size or self.fs, anchor, color, weight)

    def box(self, x, y, w, h, lines, fill="white", stroke="black", sw=0.5, size=None, rx=1.2, dash=None, sizes=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<rect x="{x * MM:.2f}" y="{y * MM:.2f}" width="{w * MM:.2f}" height="{h * MM:.2f}" '
                        f'rx="{rx * MM:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
        sizes = sizes or [size or self.fs] * len(lines)
        lh = [s_ * 1.3 for s_ in sizes]
        tot = sum(lh)
        yy = y * MM + h * MM / 2 - tot / 2
        for line, s_, l_ in zip(lines, sizes, lh):
            yy += l_
            self._rich(x * MM + w * MM / 2, yy - l_ * 0.28, line, s_, "middle", "black")

    def plus(self, x, y, r=1.6):
        X, Y, R = x * MM, y * MM, r * MM
        self.out.append(f'<circle cx="{X:.2f}" cy="{Y:.2f}" r="{R:.2f}" fill="white" stroke="black" stroke-width="0.5"/>'
                        f'<line x1="{X - R * 0.6:.2f}" y1="{Y:.2f}" x2="{X + R * 0.6:.2f}" y2="{Y:.2f}" stroke="black" stroke-width="0.5"/>'
                        f'<line x1="{X:.2f}" y1="{Y - R * 0.6:.2f}" x2="{X:.2f}" y2="{Y + R * 0.6:.2f}" stroke="black" stroke-width="0.5"/>')

    def arrow(self, pts, color="black", sw=0.55, head=2.6, dash=None):
        P = [np.array(p, float) * MM for p in pts]
        v = P[-1] - P[-2]
        v /= np.linalg.norm(v)
        nv = np.array([-v[1], v[0]])
        base = P[-1] - v * head
        line = [*P[:-1], base]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append('<polyline points="' + " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in line) +
                        f'" fill="none" stroke="{color}" stroke-width="{sw}"{d}/>')
        a, b = base + nv * head * 0.42, base - nv * head * 0.42
        self.out.append(f'<polygon points="{P[-1][0]:.2f},{P[-1][1]:.2f} {a[0]:.2f},{a[1]:.2f} {b[0]:.2f},{b[1]:.2f}" '
                        f'fill="{color}"/>')

    def frame(self, x, y, w, h, title):
        self.out.append(f'<rect x="{x * MM:.2f}" y="{y * MM:.2f}" width="{w * MM:.2f}" height="{h * MM:.2f}" rx="{2 * MM:.2f}" '
                        f'fill="#f7f7f7" stroke="#9a9a9a" stroke-width="0.5" stroke-dasharray="3 2"/>')
        self.text(x + 1.5, y + 4.2, title, size=self.fs + 1, anchor="start", weight="bold")


def build(cfg: dict) -> str:
    L = cfg["labels"]
    d = D(cfg)
    c = cfg["colors"]
    W = cfg["width_mm"]
    # ---------------- 学習時
    d.frame(0.5, 0.5, W - 1, 75, L["train"])
    # 拡散モデルの学習（上の段）
    y0, h = 9.0, 12.0
    d.box(3, y0, 27, h, L["teacher"], fill=c["data"])
    d.box(37, y0, 22, h, L["noise"])
    d.box(66, y0, 34, h, L["diffusion"], fill=c["model"])
    d.box(108, y0, W - 112, h, L["loss_diff"], fill=c["loss"], size=d.sfs)
    d.arrow([(30, y0 + h / 2), (37, y0 + h / 2)])
    d.arrow([(59, y0 + h / 2), (66, y0 + h / 2)])
    d.arrow([(100, y0 + h / 2), (108, y0 + h / 2)])
    d.arrow([(16.5, y0), (16.5, 5.6), (128, 5.6), (128, y0)], dash="2 1.4")
    d.text(72, 4.8, L["teacher_to_loss"], size=d.sfs)
    # 条件（画像特徴・拡散時刻・本数）
    ye, he = 41.0, 9.0
    d.box(37, ye, 30, he, L["image_feat"], fill=c["cond"], size=d.sfs)
    d.box(73, ye, 23, he, L["t_emb"], fill=c["cond"], size=d.sfs)
    d.box(100, ye, 23, he, L["n_emb"], fill=c["n"], size=d.sfs)
    xp, yp = 98.0, 35.5      # 時刻と本数の和
    xm, ym = 83.0, 28.5      # 画像特徴への和
    d.arrow([(84.5, ye), (84.5, yp), (xp - 1.6, yp)])
    d.arrow([(111.5, ye), (111.5, yp), (xp + 1.6, yp)])
    d.plus(xp, yp)
    d.arrow([(xp, yp - 1.6), (xp, ym), (xm + 1.6, ym)])
    d.arrow([(52, ye), (52, ym), (xm - 1.6, ym)])
    d.plus(xm, ym)
    d.arrow([(xm, ym - 1.6), (xm, y0 + h)])
    d.text(xm + 1.8, 24.2, L["kv"], size=d.sfs, anchor="start")
    d.text(37, 54.5, L["cond_note"], size=d.sfs, anchor="start", color="#444444")
    # 精製ネットワークの学習（下の段）
    y1 = 58.0
    d.box(3, y1, 27, h, L["refine_in"], fill=c["data"])
    d.box(37, y1, 34, h, L["refine"], fill=c["model"])
    d.box(78, y1, 22, h, L["refine_out"])
    d.box(108, y1 - 1.5, W - 112, h + 3, L["loss_refine"], fill=c["loss"], size=d.sfs)
    d.arrow([(30, y1 + h / 2), (37, y1 + h / 2)])
    d.arrow([(71, y1 + h / 2), (78, y1 + h / 2)])
    d.arrow([(100, y1 + h / 2), (108, y1 + h / 2)])
    d.text(54, y1 + h + 3.6, L["refine_cond"], size=d.sfs)
    # ---------------- 生成時
    g0 = 79.0
    d.frame(0.5, g0, W - 1, 33, L["gen"])
    yg = g0 + 7.5
    d.box(3, yg, 27, h, L["gen_noise"], fill=c["data"])
    d.box(37, yg, 34, h, L["gen_diffusion"], fill=c["model"])
    d.box(78, yg, 34, h, L["gen_refine"], fill=c["model"])
    d.box(119, yg, W - 123, h, L["gen_out"], fill=c["data"])
    d.arrow([(30, yg + h / 2), (37, yg + h / 2)])
    d.arrow([(71, yg + h / 2), (78, yg + h / 2)])
    d.arrow([(112, yg + h / 2), (119, yg + h / 2)])
    yc = yg + h + 4.0
    d.box(44, yc, 61, 7.5, L["gen_cond"], fill=c["cond"], size=d.sfs)
    d.arrow([(54, yc), (54, yg + h)])
    d.arrow([(95, yc), (95, yg + h)])
    H = g0 + 34
    return (f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{W * MM:.3f}pt" height="{H * MM:.3f}pt" '
            f'viewBox="0 0 {W * MM:.3f} {H * MM:.3f}"><rect width="{W * MM:.3f}" height="{H * MM:.3f}" fill="white"/>'
            + "\n".join(d.out) + "</svg>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or cfg["output"])
    if out.exists():
        raise SystemExit(f"既にある: {out}（上書きしない）")
    export(build(cfg), out, cfg.get("png_dpi", 200))


if __name__ == "__main__":
    main()
