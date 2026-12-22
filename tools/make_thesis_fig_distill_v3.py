#!/usr/bin/env python3
"""卒論 第 5 章：蒸留のネットワーク図の v3（v2 を直した版。tools/make_thesis_fig_distill_v2.py は変えない）。

v2 からの変更（12/22 ユーザーの指示）：改良の ◆ と凡例をなくす／CLIP と格子の間に軽い CNN を描く／生成時の
入力画像からも矢印を出す／「線」を「ストローク」に／(a) の下の余白を詰める
- 軽い CNN：model/SwiftSketch_model.py:233-258 の CLIPMiddle_ca。3×3 の畳み込み 3 層（1024 → 512 → 512 → 512、ReLU）で
  14 × 14 を保ち、パッチごとに 3 層の MLP（512 → 512 → 512 → 256）。拡散モデルの一部として学習する


既存の tools/make_thesis_fig_distill.py（箱だけの版）は変えない。描画の部品（D クラス）はそこから import する。

図の内容はコードで確かめたもの：
- 拡散モデル：SwiftSketch/model/SwiftSketch_model.py。arch trans_dec・emb_trans_dec 0（公開の args.json）なので、
  線のトークン（1 本 = 制御点 4 個 × (x, y) を線形層で埋め込む、InputProcess）の列が nn.TransformerDecoder
  （各層 Self-Attention → Cross-Attention → FFN、layers 8）を通る。Cross-Attention の memory（K・V）は、
  画像特徴（CLIPMiddle_layer4：CLIP RN101 の中間層、1024 チャネル × 14 × 14 = 196、embed_image_ca で線形変換）に
  拡散時刻 t の埋め込みを足したもの（emb_ca = emb + condition_emb_ca）。線のトークンには入らない
- 本数 n：SwiftSketch/ncond/model_n.py。0 初期化の表 embed_n を時刻の埋め込みに足す
- 出力は x0 の直接予測（args.json の model_mean_type start_x）。損失は制御点の L1（1.0）＋ LPIPS（0.2）
- ノイズ：cosine スケジュール、diffusion_steps 50（args.json）。x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps。
  座標は (p / キャンバス * 2 - 1) * scaling_factor 2（utils/get_data.py normalize_control_points）
- 精製ネットワーク：同じ構造で t = 0（ncond/train_refine_n.py）。学習データは学習済みの拡散モデルの生成を
  先に作っておいたもの（--points、ncond/generate_n.py --points_from）。拡散モデルは固定
- 精製の損失：LPIPS ＋ Chamfer（autoimp/train_refine_chamfer.py、F1 の設定は
  outputs/auto_improve/runs/it06_P_E3_10k/args.json：chamfer 0.5・chamfer_elem_d 4）。Chamfer の教師側の点を、
  構成要素の輪郭から 4 px 以内の点とそれ以外に分けて平均する部分が、元の SwiftSketch にない改良

絵に使う出力（GPU は使わない。すべて既存の出力）：
- 入力画像：最適化の実行の input.png
- 教師スケッチ：同じ画像の提案手法の最適化の出力（n = 16）
- 時刻 t の状態・生成の初期のノイズ：上の式で、config の乱数から CPU で計算した模式（実際の学習・生成の値ではない）
- 精製の前・後：同じ拡散の出力から作った (iii) 500 の生成と F1 の精製の後（train_refine_stages）

使い方:
    python tools/make_thesis_fig_distill_v3.py paper/configs/thesis_fig_distill_v3.yaml
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
sys.path.insert(0, str(HERE))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, esc, export, png_data_uri  # noqa: E402
from make_thesis_fig_distill import D  # noqa: E402

NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def read_strokes(path: Path) -> np.ndarray:
    """SVG の 3 次ベジエ（M x y C x y x y x y）を [n, 4, 2]、0〜1 の座標で返す"""
    s = path.read_text()
    m = re.search(r'<svg[^>]*width="([\d.]+)"', s)
    size = float(m.group(1))
    out = []
    for d in re.findall(r'\sd="([^"]+)"', s):
        v = [float(x) for x in NUM.findall(d)]
        if len(v) != 8:
            raise ValueError(f"3 次ベジエ 1 本ではない: {path}: {d[:60]}")
        out.append(np.array(v).reshape(4, 2) / size)
    return np.stack(out)


def alpha_bar(steps: int) -> np.ndarray:
    """SwiftSketch の cosine スケジュール（diffusion/gaussian_diffusion.py betas_for_alpha_bar、max_beta 0.999）"""
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
    betas = np.array([min(1 - f((i + 1) / steps) / f(i / steps), 0.999) for i in range(steps)])
    return np.cumprod(1 - betas)


def noisy(x01: np.ndarray, t: int, steps: int, seed: int, sf: float = 2.0) -> np.ndarray:
    x0 = (x01 * 2 - 1) * sf
    eps = np.random.default_rng(seed).standard_normal(x0.shape)
    ab = alpha_bar(steps)[t]
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    return (xt / sf + 1) / 2


class F(D):
    def thumb(self, x, y, s, strokes=None, image=None, width=0.013, border="#b0b0b0", pixelate=None, color="black"):
        """x, y, s は mm。strokes は 0〜1 の座標"""
        X, Y, S = x * MM, y * MM, s * MM
        inner = '<rect x="0" y="0" width="1" height="1" fill="white"/>'
        if image is not None:
            uri, _, _ = png_data_uri(image, 256)
            inner += f'<image x="0" y="0" width="1" height="1" xlink:href="{uri}" preserveAspectRatio="none"/>'
        if strokes is not None:
            for p in strokes:
                inner += (f'<path d="M {p[0,0]:.4f} {p[0,1]:.4f} C {p[1,0]:.4f} {p[1,1]:.4f} {p[2,0]:.4f} {p[2,1]:.4f} '
                          f'{p[3,0]:.4f} {p[3,1]:.4f}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linecap="round"/>')
        self.out.append(f'<svg x="{X:.2f}" y="{Y:.2f}" width="{S:.2f}" height="{S:.2f}" viewBox="0 0 1 1" '
                        f'overflow="hidden">{inner}</svg>')
        if border:
            self.out.append(f'<rect x="{X:.2f}" y="{Y:.2f}" width="{S:.2f}" height="{S:.2f}" fill="none" '
                            f'stroke="{border}" stroke-width="0.3"/>')

    def rect(self, x, y, w, h, fill="white", stroke="black", sw=0.5, rx=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<rect x="{x * MM:.2f}" y="{y * MM:.2f}" width="{w * MM:.2f}" height="{h * MM:.2f}" '
                        f'rx="{rx * MM:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def lines(self, x, y, rows, size=None, anchor="middle", color="black", lh=1.3):
        size = size or self.sfs
        for k, r in enumerate(rows):
            self.text(x, y + k * size * lh / MM, r, size=size, anchor=anchor, color=color)

    def tokens(self, x, y, n, cell, fill, stroke="#606060"):
        for i in range(n):
            self.rect(x + i * cell, y, cell * 0.82, cell * 0.82 * 1.6, fill=fill, stroke=stroke, sw=0.35, rx=0.2)

    def trapezoid(self, x, y, w, h, fill, narrow=0.55):
        """左が広く右が狭い台形（エンコーダ）"""
        X, Y, W_, H_ = x * MM, y * MM, w * MM, h * MM
        d = H_ * (1 - narrow) / 2
        self.out.append(f'<polygon points="{X:.2f},{Y:.2f} {X + W_:.2f},{Y + d:.2f} {X + W_:.2f},{Y + H_ - d:.2f} '
                        f'{X:.2f},{Y + H_:.2f}" fill="{fill}" stroke="black" stroke-width="0.5"/>')

    def grid(self, x, y, s, k, image, stroke="#7a7a7a"):
        """k × k の格子。下に入力画像を k × k に縮めたもの（パッチの位置を示すだけ）を薄く敷く"""
        im = Image.open(image).convert("RGB").resize((k, k), Image.BOX).resize((k * 8, k * 8), Image.NEAREST)
        tmp = Path(self.cfg["_tmp"]) / "grid.png"
        im.save(tmp)
        uri, _, _ = png_data_uri(tmp, k * 8)
        X, Y, S = x * MM, y * MM, s * MM
        self.out.append(f'<image x="{X:.2f}" y="{Y:.2f}" width="{S:.2f}" height="{S:.2f}" xlink:href="{uri}" '
                        f'preserveAspectRatio="none" opacity="0.45"/>')
        c = S / k
        g = "".join(f'<line x1="{X + i * c:.2f}" y1="{Y:.2f}" x2="{X + i * c:.2f}" y2="{Y + S:.2f}"/>'
                    f'<line x1="{X:.2f}" y1="{Y + i * c:.2f}" x2="{X + S:.2f}" y2="{Y + i * c:.2f}"/>' for i in range(k + 1))
        self.out.append(f'<g stroke="{stroke}" stroke-width="0.2">{g}</g>')

    def curve_arrow(self, x0, x1, y, rise, color="black"):
        """箱の上をまたぐ戻りの矢印（右端から左端へ）"""
        X0, X1, Y, R = x0 * MM, x1 * MM, y * MM, rise * MM
        self.out.append(f'<path d="M {X1:.2f} {Y:.2f} C {X1:.2f} {Y - R:.2f} {X0:.2f} {Y - R:.2f} {X0 + 0.4:.2f} {Y - 0.9:.2f}" '
                        f'fill="none" stroke="{color}" stroke-width="0.5"/>')
        hx, hy = X0, Y
        self.out.append(f'<polygon points="{hx:.2f},{hy:.2f} {hx - 1.0:.2f},{hy - 2.4:.2f} {hx + 1.4:.2f},{hy - 2.0:.2f}" '
                        f'fill="{color}"/>')


def build(cfg: dict) -> tuple[str, list[str]]:
    L, c = cfg["labels"], cfg["colors"]
    d = F(cfg)
    W = cfg["width_mm"]
    src = {k: Path(v.format(**cfg)) for k, v in cfg["sources"].items()}
    teacher = read_strokes(src["teacher"])
    raw = read_strokes(src["raw"])
    refined = read_strokes(src["refined"])
    n = cfg["n"]
    for k, s in (("teacher", teacher), ("raw", raw), ("refined", refined)):
        if len(s) != n:
            raise ValueError(f"{k} の本数が {len(s)}（n = {n} でない）")
    steps, t_show = cfg["diffusion_steps"], cfg["t_show"]
    xt = noisy(teacher, t_show, steps, cfg["noise_seed"])
    xT = noisy(teacher, steps - 1, steps, cfg["noise_seed"] + 1)
    log = [f"{k}\t{v}" for k, v in src.items()]
    log.append(f"時刻 t の状態：教師に cosine スケジュール（{steps} 段）の t = {t_show}（0 始まり）のノイズを乱数 "
               f"{cfg['noise_seed']} で加えた模式（abar = {alpha_bar(steps)[t_show]:.3f}）")
    log.append(f"生成の初期のノイズ：t = {steps - 1}（abar = {alpha_bar(steps)[steps - 1]:.5f}）、乱数 {cfg['noise_seed'] + 1} の模式"
               "（実際の生成の初期値ではない）")
    sw_t = 0.022  # サムネイルの線の太さ（0〜1 の座標）
    S = cfg["thumb_mm"]
    sfs = d.sfs

    # ================= 学習時
    y_top = 0.5
    h_train = cfg["train_h_mm"]
    d.frame(0.5, y_top, W - 1, h_train, L["train"])
    # --- (a) 拡散モデルの学習
    d.text(W - 2.0, y_top + 4.2, L["train_a"], size=sfs, anchor="end", color="#444444")
    ty = 12.0                       # サムネイルの上端
    tx_teacher, tx_noisy = 3.5, 27.5
    d.thumb(tx_teacher, ty, S, teacher, width=sw_t)
    d.lines(tx_teacher + S / 2, ty + S + 3.0, L["teacher"])
    d.arrow([(tx_teacher + S + 0.8, ty + S / 2), (tx_noisy - 0.8, ty + S / 2)])
    d.lines((tx_teacher + S + tx_noisy) / 2, ty + S / 2 - 1.6, L["add_noise"], anchor="middle")
    d.thumb(tx_noisy, ty, S, xt, width=sw_t)
    d.lines(tx_noisy + S / 2, ty + S + 3.0, L["noisy"])
    # トークンの列
    tok_y = ty + S + 10.5
    cell = 2.05
    tok_x = 3.5
    d.tokens(tok_x, tok_y, n, cell, fill="white")
    d.arrow([(tx_noisy + S / 2, ty + S + 6.6), (tx_noisy + S / 2, tok_y - 0.6)])
    d.lines(tok_x, tok_y + cell * 1.6 + 3.0, L["tokens"], anchor="start")
    # 1 個 = 1 本（制御点 4 個）の吹き出し
    bz = np.array([[0.0, 1.0], [0.25, -0.2], [0.75, 1.3], [1.0, 0.1]])
    bx, by, bw, bh = tok_x + 17.5, tok_y + cell * 1.6 + 1.0, 7.0, 3.4
    P = [(bx + p[0] * bw, by + p[1] * bh) for p in bz]
    d.out.append(f'<path d="M {P[0][0] * MM:.2f} {P[0][1] * MM:.2f} C {P[1][0] * MM:.2f} {P[1][1] * MM:.2f} '
                 f'{P[2][0] * MM:.2f} {P[2][1] * MM:.2f} {P[3][0] * MM:.2f} {P[3][1] * MM:.2f}" fill="none" '
                 f'stroke="black" stroke-width="0.7"/>')
    d.out.append(f'<polyline points="{" ".join(f"{p[0] * MM:.2f},{p[1] * MM:.2f}" for p in P)}" fill="none" '
                 f'stroke="#9a9a9a" stroke-width="0.3" stroke-dasharray="1 0.8"/>')
    for p in P:
        d.out.append(f'<circle cx="{p[0] * MM:.2f}" cy="{p[1] * MM:.2f}" r="0.8" fill="black"/>')
    d.lines(bx + bw + 1.8, by + 1.4, L["token_note"], size=sfs * 0.9, anchor="start")
    # 拡散モデル（Transformer デコーダ）
    dx, dy, dw, dh = 49.0, 14.0, 57.0, 27.0
    d.rect(dx, dy, dw, dh, fill=c["model"], stroke="black", sw=0.6, rx=1.6)
    d.text(dx + dw / 2, dy - 1.6, L["decoder"], size=d.fs)
    sub_w, sub_h, gap = 15.0, 15.0, 3.0
    sx0 = dx + 3.0
    sy = dy + 3.0
    subs = []
    for i, key in enumerate(("self_attn", "cross_attn", "ffn")):
        x = sx0 + i * (sub_w + gap)
        d.rect(x, sy, sub_w, sub_h, fill="white", stroke="#404040", sw=0.45, rx=0.8)
        rows = L[key]
        d.lines(x + sub_w / 2, sy + sub_h / 2 - (len(rows) - 1) * sfs * 0.65 / MM + 0.9, rows, size=sfs * 0.95)
        subs.append(x)
        if i:
            d.arrow([(x - gap + 0.3, sy + sub_h / 2), (x - 0.3, sy + sub_h / 2)])
    d.text(dx + dw - 2.0, dy + dh - 2.2, L["layers"], size=d.fs, anchor="end")
    # トークン → Self-Attention
    tok_end = tok_x + n * cell
    d.arrow([(tok_end + 0.3, tok_y + cell * 0.8), (subs[0] - 2.0, tok_y + cell * 0.8), (subs[0] - 2.0, sy + sub_h / 2),
             (subs[0] - 0.3, sy + sub_h / 2)])
    # 損失
    lx, lw = dx + dw + 11.0, W - (dx + dw + 11.0) - 2.5
    ly, lh = dy + 4.0, 15.0
    d.rect(lx, ly, lw, lh, fill=c["loss"], stroke="black", sw=0.5, rx=1.0)
    d.lines(lx + lw / 2, ly + 5.0, L["loss_diff"], size=sfs)
    d.arrow([(dx + dw + 0.3, ly + lh / 2), (lx - 0.3, ly + lh / 2)])
    d.lines((dx + dw + lx) / 2, ly + lh / 2 - 4.6, L["pred"], size=sfs * 0.9)
    # 正解（教師）→ 損失
    d.arrow([(tx_teacher + S / 2, ty - 0.3), (tx_teacher + S / 2, 7.8), (lx + lw / 2, 7.8), (lx + lw / 2, ly - 0.3)],
            dash="2 1.4")
    d.text((dx + dw / 2 + lx + lw / 2) / 2 + 12, 7.0, L["gt"], size=sfs)
    # 条件：入力画像 → CLIP → 14 × 14 → ＋（時刻・本数の埋め込み）→ K・V
    cy = dy + dh + 8.0
    gs = 13.0
    gx = subs[1] + sub_w / 2 - gs / 2
    cw_, g4 = 8.0, 4.5
    ew = 12.0
    ix = gx - g4 - cw_ - g4 - ew - g4 - gs
    d.thumb(ix, cy, gs, image=src["input"])
    d.lines(ix + gs / 2, cy + gs + 3.0, L["input"])
    ex = ix + gs + g4
    d.trapezoid(ex, cy + 0.5, ew, gs - 1.0, fill=c["frozen"])
    d.lines(ex + ew / 2 - 0.6, cy + gs / 2 + 0.9, L["clip"], size=sfs * 0.9)
    d.lines(ex + ew / 2, cy + gs + 3.0, L["clip_note"])
    d.arrow([(ix + gs + 0.2, cy + gs / 2), (ex - 0.2, cy + gs / 2)])
    kx = ex + ew + g4
    d.rect(kx, cy + 2.5, cw_, gs - 5.0, fill=c["model"], stroke="black", sw=0.5, rx=0.8)
    d.lines(kx + cw_ / 2, cy + gs / 2 + 0.9, L["cnn"], size=sfs * 0.9)
    d.lines(kx + cw_ / 2, cy + gs + 3.0, L["cnn_note"])
    d.arrow([(ex + ew + 0.2, cy + gs / 2), (kx - 0.2, cy + gs / 2)])
    ex, ew = kx, cw_  # 次の矢印は CNN から格子へ
    d.grid(gx, cy, gs, 14, src["input"])
    d.arrow([(ex + ew + 0.2, cy + gs / 2), (gx - 0.3, cy + gs / 2)])
    d.lines(gx + gs / 2, cy + gs + 3.0, L["patches"])
    px, py = gx + gs / 2, dy + dh + 3.6
    d.arrow([(px, cy - 0.3), (px, py + 1.6)])
    d.plus(px, py)
    d.arrow([(px, py - 1.6), (px, sy + sub_h + 0.3)])
    d.text(px + 1.2, sy + sub_h + 3.6, L["kv"], size=sfs * 0.9, anchor="start")
    # 時刻と本数の埋め込み
    bx0 = gx + gs + 9.0
    bw_, bh_ = 15.0, 8.0
    by_ = cy + 1.5
    d.box(bx0, by_, bw_, bh_, L["t_emb"], fill="white", size=sfs * 0.95)
    d.box(bx0 + bw_ + 4.0, by_, bw_, bh_, L["n_emb"], fill=c["n"], size=sfs * 0.95)
    qx, qy = bx0 + bw_ + 2.0, by_ - 3.2
    d.arrow([(bx0 + bw_ / 2, by_ - 0.2), (bx0 + bw_ / 2, qy), (qx - 1.6, qy)])
    d.arrow([(bx0 + bw_ * 1.5 + 4.0, by_ - 0.2), (bx0 + bw_ * 1.5 + 4.0, qy), (qx + 1.6, qy)])
    d.plus(qx, qy)
    d.arrow([(qx, qy - 1.6), (qx, py), (px + 1.6, py)])
    d.lines(bx0, by_ + bh_ + 3.6, L["cond_note"], anchor="start", color="#444444")

    # --- (b) 精製ネットワークの学習
    ry = cy + gs + 11.5
    d.out.append(f'<line x1="{2.0 * MM:.2f}" y1="{(ry - 4.0) * MM:.2f}" x2="{(W - 2.0) * MM:.2f}" y2="{(ry - 4.0) * MM:.2f}" '
                 f'stroke="#c8c8c8" stroke-width="0.4" stroke-dasharray="2 1.5"/>')
    d.text(W - 2.0, ry - 4.0 + 3.6, L["train_b"], size=sfs, anchor="end", color="#444444")
    fx, fw, fh = 3.5, 30.0, 12.0
    d.rect(fx, ry + 1.5, fw, fh, fill=c["frozen"], stroke="#606060", sw=0.5, rx=1.0, dash="2 1")
    d.lines(fx + fw / 2, ry + 1.5 + fh / 2 - 1.2, L["frozen_diff"], size=sfs * 0.95)
    rx_ = fx + fw + 6.0
    d.thumb(rx_, ry, S, raw, width=sw_t)
    d.arrow([(fx + fw + 0.3, ry + S / 2), (rx_ - 0.3, ry + S / 2)])
    d.lines(rx_ + S / 2, ry + S + 3.0, L["raw"])
    mx, mw = rx_ + S + 6.0, 27.0
    d.box(mx, ry + 1.5, mw, fh, L["refine"], fill=c["model"], size=sfs)
    d.arrow([(rx_ + S + 0.3, ry + S / 2), (mx - 0.3, ry + S / 2)])
    d.lines(mx + mw / 2, ry + S + 3.0, L["refine_cond"])
    ox = mx + mw + 6.0
    d.thumb(ox, ry, S, refined, width=sw_t)
    d.arrow([(mx + mw + 0.3, ry + S / 2), (ox - 0.3, ry + S / 2)])
    d.lines(ox + S / 2, ry + S + 3.0, L["refined"])
    lx2 = ox + S + 6.0
    lw2 = W - lx2 - 2.5
    lh2 = 12.0
    ly2 = ry + 1.0
    d.box(lx2, ly2, lw2, lh2, L["loss_refine"], fill=c["loss"], size=sfs, rx=1.0)
    d.arrow([(ox + S + 0.3, ry + S / 2), (lx2 - 0.3, ry + S / 2)])

    # ================= 生成時
    g0 = y_top + h_train + 3.0
    gh = cfg["gen_h_mm"]
    d.frame(0.5, g0, W - 1, gh, L["gen"])
    gy = g0 + 8.0
    nx = 3.5
    d.thumb(nx, gy, S, xT, width=sw_t)
    d.lines(nx + S / 2, gy + S + 3.0, L["gen_noise"])
    ddx, ddw = nx + S + 6.0, 30.0
    d.box(ddx, gy + 1.5, ddw, 12.0, L["gen_diffusion"], fill=c["model"], size=sfs)
    d.curve_arrow(ddx + 5.0, ddx + ddw - 7.0, gy + 1.5, 5.5)
    d.text(ddx + ddw - 4.0, gy - 2.0, L["gen_steps"], size=sfs * 0.95, anchor="start")
    d.arrow([(nx + S + 0.3, gy + S / 2), (ddx - 0.3, gy + S / 2)])
    rx2 = ddx + ddw + 6.0
    d.thumb(rx2, gy, S, raw, width=sw_t)
    d.arrow([(ddx + ddw + 0.3, gy + S / 2), (rx2 - 0.3, gy + S / 2)])
    d.lines(rx2 + S / 2, gy + S + 3.0, L["gen_raw"])
    mx2, mw2 = rx2 + S + 6.0, 24.0
    d.box(mx2, gy + 1.5, mw2, 12.0, L["gen_refine"], fill=c["model"], size=sfs)
    d.arrow([(rx2 + S + 0.3, gy + S / 2), (mx2 - 0.3, gy + S / 2)])
    ox2 = mx2 + mw2 + 6.0
    d.thumb(ox2, gy, S, refined, width=sw_t)
    d.arrow([(mx2 + mw2 + 0.3, gy + S / 2), (ox2 - 0.3, gy + S / 2)])
    d.lines(ox2 + S / 2, gy + S + 3.0, L["gen_out"])
    # 条件（入力画像と本数）
    cx2 = ox2 + S + 7.0
    cs = 11.0
    d.thumb(cx2, gy, cs, image=src["input"])
    d.lines(cx2 + cs / 2, gy - 1.2, L["gen_input"], size=sfs * 0.95)
    d.box(cx2 - 1.0, gy + cs + 2.0, cs + 2.0, 5.5, L["gen_n"], fill=c["n"], size=sfs)
    yb = gy + S + 7.6
    xc = cx2 + cs / 2
    xr = cx2 + cs + 3.0
    d.out.append(f'<polyline points="{(cx2 + cs) * MM:.2f},{(gy + cs / 2) * MM:.2f} {xr * MM:.2f},{(gy + cs / 2) * MM:.2f} '
                 f'{xr * MM:.2f},{yb * MM:.2f} {(ddx + ddw / 2) * MM:.2f},{yb * MM:.2f}" fill="none" stroke="black" '
                 f'stroke-width="0.5"/>')
    d.out.append(f'<line x1="{xc * MM:.2f}" y1="{(gy + cs + 7.5) * MM:.2f}" x2="{xc * MM:.2f}" y2="{yb * MM:.2f}" '
                 f'stroke="black" stroke-width="0.5"/>')
    d.out.append(f'<circle cx="{xc * MM:.2f}" cy="{yb * MM:.2f}" r="0.9" fill="black"/>')
    d.arrow([(ddx + ddw / 2, yb), (ddx + ddw / 2, gy + 13.8)])
    d.arrow([(mx2 + mw2 / 2, yb), (mx2 + mw2 / 2, gy + 13.8)])
    d.text((ddx + ddw / 2 + xc) / 2 + 8, yb + 3.0, L["gen_cond"], size=sfs * 0.95)
    H = g0 + gh + 0.5
    log.append(f"図の大きさ: {W:.1f} × {H:.1f} mm")
    svg = (f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{W * MM:.3f}pt" height="{H * MM:.3f}pt" '
           f'viewBox="0 0 {W * MM:.3f} {H * MM:.3f}"><rect width="{W * MM:.3f}" height="{H * MM:.3f}" fill="white"/>'
           + "\n".join(d.out) + "</svg>")
    return svg, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or cfg["output"])
    if out.exists():
        raise SystemExit(f"既にある: {out}（上書きしない）")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cfg["_tmp"] = tmp
        svg, log = build(cfg)
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
