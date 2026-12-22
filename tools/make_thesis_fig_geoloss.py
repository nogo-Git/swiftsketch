#!/usr/bin/env python3
"""卒論の図：幾何損失（位置項と被覆項）の模式図。

1 枚の画像の頭のまわりを切り出し，参照輪郭（外形と目の輪郭）と，外形にだけ沿う数本のストロークを描く。
  (a) 位置項：ストロークの点から，最も近い参照輪郭の点への矢印（短い）
  (b) 被覆項：参照輪郭の点から，最も近いストロークの点への矢印（目の輪郭からは長い）

- 外形：評価画像の前景マスク（SDXL_samples/<cls>/<image>.npz の mask，元の座標系 512^2）
- 目：主表の V2・n = 16・乱数 0 の run の意味のキャッシュのマスク（masks_<segmentation_key>.npz）を
  元の座標系へ戻したもの（tools/summarize_main_v2.py の Reference と同じ to_original）と前景の積
- 参照輪郭の画素：マスクの内側 1 画素幅の境界（losses/geo_loss.py の mask_contour と同じ）
- ストローク：模式のためのもの（最適化の出力ではない）。外形の輪郭の一部を内側へ offset_px ずらし，
  平滑化した曲線。矢印の先は，参照輪郭の画素・ストロークの折れ線の点のうち最も近いもの（実際に計算）

既存の出力は読むだけ。GPU は使わない。

使い方:
    python tools/make_thesis_fig_geoloss.py paper/configs/thesis_fig_geoloss.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paper" / "scripts"))
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, esc, export, png_data_uri, resolve  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from make_thesis_fig_init import load_config  # noqa: E402


def inner_boundary(m: np.ndarray) -> np.ndarray:
    return m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))


def contours_of(m: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(float) for c in cs if len(c) >= 8]


def resample(c: np.ndarray, step: float, closed: bool) -> np.ndarray:
    pts = np.vstack([c, c[:1]]) if closed else c
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def load(cfg: dict) -> dict:
    root, image, cls = cfg["root"], cfg["image"], cfg["class_name"]
    run = resolve(cfg["run"], root=root, image=image, cls=cls)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    config = load_config(run)
    masks = np.load(resolve(cfg["cache"], root=root) / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz")
    names = list(masks["names"])
    fg_path = resolve(cfg["foreground"], root=root, image=image, cls=cls)
    fg = np.load(fg_path, allow_pickle=True)["mask"] > 0
    eye = to_original(masks[f"mask_{names.index(cfg['element']):04d}"], config) & fg
    return {"run": run, "fg": fg, "eye": eye, "fg_path": fg_path, "input": run / "input.png"}


def make_strokes(fg: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """外形の輪郭の弧（config の arcs：弧長の範囲 [s0, s1]，外形の輪郭の始点からの px）を内側へずらした曲線。"""
    outline = max(contours_of(fg), key=len)
    pts = resample(outline, 1.0, closed=True)
    sm = np.stack([gaussian_filter1d(pts[:, i], 6, mode="wrap") for i in range(2)], axis=1)
    tang = np.gradient(sm, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    # 内向きの向きをそろえる（前景の中に入る向き）
    probe = np.round(sm + normal * 3).astype(int)
    probe = np.clip(probe, 0, fg.shape[0] - 1)
    inside = fg[probe[:, 1], probe[:, 0]].mean()
    if inside < 0.5:
        normal = -normal
    out = []
    for s0, s1 in cfg["arcs"]:
        idx = np.arange(int(s0), int(s1)) % len(sm)
        out.append(sm[idx] + normal[idx] * cfg["offset_px"])
    return out


def build(cfg: dict) -> tuple[str, list[str], dict]:
    d = load(cfg)
    fg, eye = d["fg"], d["eye"]
    ref = inner_boundary(fg) | inner_boundary(eye)
    _, (ny, nx) = distance_transform_edt(~ref, return_indices=True)
    strokes = make_strokes(fg, cfg)
    stroke_pts = np.vstack([resample(s, 1.0, closed=False) for s in strokes])

    x0, y0, size = cfg["crop"]["x"], cfg["crop"]["y"], cfg["crop"]["size"]
    cell = cfg["panel_mm"] * MM
    unit = cell / size  # 1 px あたりの pt
    font, fs, sfs = cfg["font_family"], cfg["font_size_pt"], cfg["small_font_pt"]
    col = cfg["colors"]

    def poly(c, color, width_pt, closed=False, dash=None):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in c)
        tag = "polygon" if closed else "polyline"
        da = f' stroke-dasharray="{" ".join(f"{v / unit:.2f}" for v in dash)}"' if dash else ""
        return (f'<{tag} points="{p}" fill="none" stroke="{color}" stroke-width="{width_pt / unit:.2f}" '
                f'stroke-linejoin="round" stroke-linecap="round"{da}/>')

    def arrow(a, b, color, width_pt=0.55, head_pt=2.6):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = b - a
        L = np.linalg.norm(v)
        if L < 1e-6:
            return ""
        v /= L
        head = min(head_pt / unit, 0.6 * L)
        nv = np.array([-v[1], v[0]])
        base = b - v * head
        p1, p2 = base + nv * head * 0.42, base - nv * head * 0.42
        return (f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{base[0]:.2f}" y2="{base[1]:.2f}" stroke="{color}" '
                f'stroke-width="{width_pt / unit:.2f}"/>'
                f'<polygon points="{b[0]:.2f},{b[1]:.2f} {p1[0]:.2f},{p1[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}" fill="{color}"/>'
                f'<circle cx="{a[0]:.2f}" cy="{a[1]:.2f}" r="{0.75 / unit:.2f}" fill="{color}"/>')

    uri, _, _ = png_data_uri(d["input"], 512)
    base = [f'<rect x="0" y="0" width="512" height="512" fill="white"/>',
            f'<image x="0" y="0" width="512" height="512" xlink:href="{uri}" preserveAspectRatio="none" '
            f'opacity="{cfg["underlay_opacity"]}"/>']
    for c in contours_of(fg):
        base.append(poly(c, col["outline"], cfg["contour_pt"], closed=True))
    for c in contours_of(eye):
        base.append(poly(c, col["eye"], cfg["contour_pt"], closed=True))
    for s in strokes:
        base.append(poly(s, col["stroke"], cfg["stroke_pt"]))

    def in_crop(p, m=4):
        return x0 + m <= p[0] <= x0 + size - m and y0 + m <= p[1] <= y0 + size - m

    # (a) 位置項：ストロークの点 → 最も近い参照輪郭の画素
    pos, pos_len = [], []
    for s in strokes:
        rs = resample(s, cfg["pos_step_px"], closed=False)[1:]
        for p in rs:
            if not in_crop(p):
                continue
            ix, iy = int(round(p[0])), int(round(p[1]))
            q = np.array([nx[iy, ix], ny[iy, ix]], float)
            pos.append(arrow(p, q, col["pos"]))
            pos_len.append(float(np.linalg.norm(q - p)))
    # (b) 被覆項：参照輪郭の点 → 最も近いストロークの点
    cov, cov_eye, cov_out = [], [], []
    for c in contours_of(eye):
        for p in resample(c, cfg["cov_eye_step_px"], closed=True):
            q = stroke_pts[np.argmin(np.linalg.norm(stroke_pts - p, axis=1))]
            cov.append(arrow(p, q, col["cov_eye"]))
            cov_eye.append(float(np.linalg.norm(q - p)))
    outline = max(contours_of(fg), key=len)
    for p in resample(outline, cfg["cov_outline_step_px"], closed=True):
        if not in_crop(p, 10):
            continue
        q = stroke_pts[np.argmin(np.linalg.norm(stroke_pts - p, axis=1))]
        cov.append(arrow(p, q, col["cov_outline"]))
        cov_out.append(float(np.linalg.norm(q - p)))

    gap = cfg["gap_mm"] * MM
    label_h = fs * 3.2
    legend_h = sfs * 2.2
    total_w = 2 * cell + gap
    total_h = cell + label_h + legend_h
    out = [f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w:.3f}pt" height="{total_h:.3f}pt" '
           f'viewBox="0 0 {total_w:.3f} {total_h:.3f}">',
           f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>']
    vb = f"{x0} {y0} {size} {size}"
    for i, extra in enumerate((pos, cov)):
        x = i * (cell + gap)
        out.append(f'<svg x="{x:.3f}" y="0" width="{cell:.3f}" height="{cell:.3f}" viewBox="{vb}" '
                   f'preserveAspectRatio="xMidYMid slice" overflow="hidden">{"".join(base)}{"".join(extra)}</svg>')
        out.append(f'<rect x="{x + 0.15:.3f}" y="0.15" width="{cell - 0.3:.3f}" height="{cell - 0.3:.3f}" '
                   f'fill="none" stroke="#b0b0b0" stroke-width="0.3"/>')
        title, sub = cfg["labels"][i]
        out.append(f'<text x="{x + cell / 2:.3f}" y="{cell + fs * 1.3:.3f}" font-family="{font}" font-size="{fs}" '
                   f'text-anchor="middle">{esc(title)}</text>')
        out.append(f'<text x="{x + cell / 2:.3f}" y="{cell + fs * 2.6:.3f}" font-family="{font}" font-size="{sfs}" '
                   f'text-anchor="middle">{esc(sub)}</text>')
    # 凡例
    ly = cell + label_h + sfs * 1.2
    items = [("line", col["outline"], cfg["legend"]["outline"]), ("line", col["eye"], cfg["legend"]["eye"]),
             ("thick", col["stroke"], cfg["legend"]["stroke"]), ("arrow", col["pos"], cfg["legend"]["pos"]),
             ("arrow", col["cov_eye"], cfg["legend"]["cov_eye"]), ("arrow", col["cov_outline"], cfg["legend"]["cov_outline"])]
    seen = set()  # 同じ色・同じ文の項目は 1 つにまとめる（設定で文をそろえたとき）
    items = [it for it in items if not (it in seen or seen.add(it))]
    xx = 0.0
    sw = 1.8 * sfs
    for kind, c, text in items:
        yy = ly - sfs * 0.35
        if kind == "arrow":
            out.append(f'<line x1="{xx:.2f}" y1="{yy:.2f}" x2="{xx + sw - 2.2:.2f}" y2="{yy:.2f}" stroke="{c}" stroke-width="0.6"/>'
                       f'<polygon points="{xx + sw:.2f},{yy:.2f} {xx + sw - 2.4:.2f},{yy - 1.1:.2f} {xx + sw - 2.4:.2f},{yy + 1.1:.2f}" fill="{c}"/>')
        else:
            w = 1.6 if kind == "thick" else cfg["contour_pt"]
            out.append(f'<line x1="{xx:.2f}" y1="{yy:.2f}" x2="{xx + sw:.2f}" y2="{yy:.2f}" stroke="{c}" '
                       f'stroke-width="{w}" stroke-linecap="round"/>')
        out.append(f'<text x="{xx + sw + sfs * 0.35:.2f}" y="{ly:.2f}" font-family="{font}" font-size="{sfs}">{esc(text)}</text>')
        xx += sw + sfs * 0.35 + len(text) * sfs * 0.98 + sfs * 1.0
    out.append("</svg>")
    if xx > total_w + 1:
        print(f"[warn] 凡例が幅を超える：{xx:.1f} > {total_w:.1f} pt", file=sys.stderr)
    stats = {"pos_mean_px": float(np.mean(pos_len)), "pos_max_px": float(np.max(pos_len)), "n_pos": len(pos_len),
             "cov_eye_mean_px": float(np.mean(cov_eye)), "n_cov_eye": len(cov_eye),
             "cov_outline_mean_px": float(np.mean(cov_out)), "n_cov_outline": len(cov_out)}
    used = [str(d["input"]), str(d["fg_path"]), str(d["run"] / "meta.json"), str(d["run"] / "config.npy")]
    return "\n".join(out), used, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", help="config の output を上書き（試し描き用）")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or cfg["output"])
    if out.exists():
        raise SystemExit(f"既にある: {out}（上書きしない）")
    svg, used, stats = build(cfg)
    export(svg, out, cfg.get("png_dpi", 200))
    lines = used + ["", "矢印の長さ（px、元の座標系 512^2。模式のストロークに対する値）"] + \
        [f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in stats.items()]
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
