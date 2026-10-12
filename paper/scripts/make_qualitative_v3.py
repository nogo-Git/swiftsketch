#!/usr/bin/env python3
"""定性評価の図（図 fig:qualitative）を作る。

行 = 画像，列 = 入力画像 | 手法 A の n = 32, 24, 16 | 手法 B の n = 32, 24, 16。
各スケッチの SVG をベクタのまま 1 枚の SVG に合成し，PDF / PNG に変換する。
線幅は SVG（512^2）に書かれた値をそのまま使う（図1と同じ方針）。

make_qualitative.py の v2: 列の見出し（入力画像，手法名，n）を画像の下に置く。
2 段の見出しは n が画像に近い側（上の段），手法名がその下で，区切り線は 2 段の間。
見出しの帯の高さは同じなので図の大きさは変わらない。

v3: 丸を細い破線にし（highlight_style の width，dash_pt），半径を radius_scale 倍にする
（highlights の各行の radius_scale があればそちらを使う）。
広げた円がキャンバスの端（keep_inside_px）からはみ出す場合は中心を内側へずらす。
それ以外は v2 と同じ。

使い方:
    python paper/scripts/make_qualitative_v3.py paper/configs/qualitative_v3.yaml
    python paper/scripts/make_qualitative_v3.py paper/configs/qualitative_v3.yaml --images rabbit_1 horse_3
    python paper/scripts/make_qualitative_v3.py paper/configs/qualitative_v3.yaml --check   # パスの確認のみ

依存: pyyaml, cairosvg, pillow
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

MM = 72.0 / 25.4  # 1 mm を pt に（SVG の単位は pt として扱う）
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


# ---------------------------------------------------------------- paths
def resolve(pattern: str, **kw) -> Path:
    """{root} {image} {cls} {n} {seed} を埋めてパスを返す。* を含む場合は glob で 1 件に絞る。"""
    p = pattern.format(**kw)
    if any(ch in p for ch in "*?["):
        hits = sorted(glob.glob(p))
        if len(hits) != 1:
            raise FileNotFoundError(f"glob が {len(hits)} 件に一致: {p}" + (f"\n  {hits[:5]}" if hits else ""))
        return Path(hits[0])
    return Path(p)


def class_of(image: str) -> str:
    return re.sub(r"_\d+$", "", image)


# ---------------------------------------------------------------- svg helpers
def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1]


def load_sketch_svg(path: Path, prefix: str) -> tuple[str, tuple[float, float, float, float]]:
    """SVG を読み，(子要素の文字列, viewBox) を返す。id の衝突を避けるため prefix を付ける。"""
    tree = ET.parse(path)
    root = tree.getroot()
    if root.get("viewBox"):
        vb = tuple(float(v) for v in re.split(r"[ ,]+", root.get("viewBox").strip()))
    else:
        w = float(re.sub(r"[a-z]+$", "", root.get("width", "512")))
        h = float(re.sub(r"[a-z]+$", "", root.get("height", "512")))
        vb = (0.0, 0.0, w, h)
    body = "".join(ET.tostring(ch, encoding="unicode") for ch in root)
    # 背景の白い rect は不要（セル側で白を敷く）だが，残しても害はないのでそのまま
    # id の付け替え
    body = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', body)
    body = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{prefix}{m.group(1)})", body)
    body = re.sub(r'(href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{prefix}{m.group(2)}"', body)
    return body, vb  # type: ignore[return-value]


def png_data_uri(path: Path, size: int | None = None) -> tuple[str, int, int]:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), im.width, im.height


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- layout
def build_svg(cfg: dict, images: list[str], check_only: bool = False) -> str:
    n_list = cfg["n_list"]
    methods = cfg["methods"]
    canvas = cfg.get("canvas", 512)
    crop = cfg.get("crop") or [0, 0, canvas, canvas]
    cx0, cy0, cx1, cy1 = crop
    cw, ch = cx1 - cx0, cy1 - cy0

    cell_w = cfg.get("cell_mm", 23.0) * MM
    cell_h = cell_w * ch / cw
    gap = cfg.get("gap_mm", 0.8) * MM
    ggap = cfg.get("group_gap_mm", 2.5) * MM
    rgap = cfg.get("row_gap_mm", 0.8) * MM
    font = cfg.get("font_family", "Noto Sans CJK JP")
    fs = cfg.get("font_size_pt", 8.0)
    show_rowlabel = cfg.get("row_labels", False)
    rowlabel_w = (fs * 1.6) if show_rowlabel else 0.0
    header_h = fs * 1.5 * 2 if len(methods) else 0
    border = cfg.get("cell_border", True)
    hl_cfg = cfg.get("highlights") or {}
    hl_style = cfg.get("highlight_style", {"color": "#d62728", "width": 6.0, "dash": None})
    if hl_style.get("dash_pt"):  # 印刷時の pt からキャンバスの単位へ
        unit_pt = cell_w / cw
        hl_style = {**hl_style, "dash": " ".join(f"{d / unit_pt:.3f}" for d in hl_style["dash_pt"])}

    # 列の x 座標
    cols: list[tuple[str, int | None, float]] = []  # (method_key or "input", n, x)
    x = rowlabel_w
    cols.append(("input", None, x))
    x += cell_w
    for m in methods:
        x += ggap
        for j, n in enumerate(n_list):
            if j:
                x += gap
            cols.append((m["key"], n, x))
            x += cell_w
    total_w = x
    body_h = len(images) * cell_h + (len(images) - 1) * rgap
    total_h = body_h + header_h

    out: list[str] = []
    out.append(
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" '
        f'width="{total_w:.3f}pt" height="{total_h:.3f}pt" viewBox="0 0 {total_w:.3f} {total_h:.3f}">'
    )
    out.append(f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>')
    tstyle = f'font-family="{font}" font-size="{fs}" fill="black" text-anchor="middle"'

    # ---- header（画像の下）
    # 上に置いていたときの 2 段（各 1.5 fs，ベースラインは段の上端から 1.15 fs）を
    # 段の順番だけ入れ替えて画像の下に置く。n の段が画像に近く，手法名の段がその下
    if header_h:
        y2 = body_h + fs * 1.15  # n の段のベースライン
        y1 = body_h + fs * 1.5 + fs * 1.15  # 手法名の段のベースライン
        # 入力画像（2 段ぶんの中央）
        out.append(f'<text x="{rowlabel_w + cell_w / 2:.3f}" y="{(y1 + y2) / 2:.3f}" {tstyle}>'
                   f'{esc(cfg.get("input_label", "入力画像"))}</text>')
        for m in methods:
            xs = [c[2] for c in cols if c[0] == m["key"]]
            gx0, gx1 = xs[0], xs[-1] + cell_w
            out.append(f'<text x="{(gx0 + gx1) / 2:.3f}" y="{y1:.3f}" {tstyle}>{esc(m["label"])}</text>')
            ly = y2 + fs * 0.35  # 2 段の境目（n の段と手法名の段の間）
            out.append(f'<line x1="{gx0 + 1:.3f}" y1="{ly:.3f}" x2="{gx1 - 1:.3f}" y2="{ly:.3f}" '
                       f'stroke="black" stroke-width="0.4"/>')
            for (k, n, cx) in cols:
                if k != m["key"]:
                    continue
                # cairosvg は tspan の後続文字を正しく送らないので，n と「= 32」を別要素で置く
                xc = cx + cell_w / 2
                nstyle = tstyle.replace(f'font-family="{font}"', f'font-family="{cfg.get("math_font", "DejaVu Serif")}"')
                out.append(f'<text x="{xc - 0.95 * fs:.3f}" y="{y2:.3f}" {nstyle} text-anchor="end" '
                           f'font-style="italic">n</text>'.replace('text-anchor="middle" ', ''))
                out.append(f'<text x="{xc - 0.7 * fs:.3f}" y="{y2:.3f}" {nstyle} text-anchor="start">'
                           f'= {n}</text>'.replace('text-anchor="middle" ', ''))

    # ---- rows
    missing: list[str] = []
    uid = 0
    for r, image in enumerate(images):
        y = r * (cell_h + rgap)
        if show_rowlabel:
            ty = y + cell_h / 2
            out.append(f'<text x="{fs * 0.9:.3f}" y="{ty:.3f}" {tstyle} '
                       f'transform="rotate(-90 {fs * 0.9:.3f} {ty:.3f})">{esc(class_of(image))}</text>')
        for (k, n, x) in cols:
            uid += 1
            nested_open = (f'<svg x="{x:.3f}" y="{y:.3f}" width="{cell_w:.3f}" height="{cell_h:.3f}" '
                           f'viewBox="{cx0} {cy0} {cw} {ch}" preserveAspectRatio="xMidYMid slice" overflow="hidden">')
            try:
                if k == "input":
                    p = resolve(cfg["input_image"], root=cfg.get("root", ""), image=image, cls=class_of(image))
                    if not p.exists():
                        raise FileNotFoundError(p)
                    if check_only:
                        continue
                    uri, _, _ = png_data_uri(p, canvas)
                    inner = (f'<image x="0" y="0" width="{canvas}" height="{canvas}" '
                             f'xlink:href="{uri}" preserveAspectRatio="none"/>')
                else:
                    m = next(mm for mm in methods if mm["key"] == k)
                    pat = (m.get("svg_overrides") or {}).get(image, m["svg"])
                    if isinstance(pat, dict):  # n ごとに置き場所が違う場合 {16: ..., 24: ..., 32: ...}
                        pat = pat.get(n, pat.get(str(n), m["svg"]))
                    p = resolve(pat, root=cfg.get("root", ""), image=image, cls=class_of(image),
                                n=n, seed=m.get("seed", 0))
                    if not p.exists():
                        raise FileNotFoundError(p)
                    if check_only:
                        continue
                    body, vb = load_sketch_svg(p, f"c{uid}_")
                    sx, sy = canvas / vb[2], canvas / vb[3]
                    inner = (f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="white"/>'
                             f'<g transform="scale({sx} {sy}) translate({-vb[0]} {-vb[1]})">{body}</g>')
                    for h in hl_cfg.get(image, []) or []:
                        if h.get("method", k) == k and h.get("n", n) == n:
                            dash = f' stroke-dasharray="{hl_style["dash"]}"' if hl_style.get("dash") else ""
                            hcx, hcy, hr = scaled_circle(h, hl_style, canvas)
                            inner += (f'<circle cx="{hcx:.2f}" cy="{hcy:.2f}" r="{hr:.2f}" fill="none" '
                                      f'stroke="{hl_style["color"]}" stroke-width="{hl_style["width"]}"{dash}/>')
            except (FileNotFoundError, StopIteration) as e:
                missing.append(f"{image} / {k} / n={n}: {e}")
                if check_only:
                    continue
                inner = (f'<rect x="0" y="0" width="{canvas}" height="{canvas}" fill="#f3f3f3"/>'
                         f'<text x="{canvas / 2}" y="{canvas / 2}" font-size="40" text-anchor="middle" '
                         f'fill="#c00">missing</text>')
            out.append(nested_open + inner + "</svg>")
            if border:
                out.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{cell_w:.3f}" height="{cell_h:.3f}" '
                           f'fill="none" stroke="#b0b0b0" stroke-width="0.3"/>')
    out.append("</svg>")

    if missing:
        print(f"[warn] 見つからないファイル {len(missing)} 件:", file=sys.stderr)
        for s in missing:
            print("   ", s, file=sys.stderr)
    return "\n".join(out)


def scaled_circle(h: dict, style: dict, canvas: int) -> tuple[float, float, float]:
    """丸の (cx, cy, r)。半径を radius_scale 倍にし，端からはみ出す分だけ中心を内側へずらす。"""
    r = h["r"] * h.get("radius_scale", style.get("radius_scale", 1.0))
    cx, cy = float(h["cx"]), float(h["cy"])
    margin = style.get("keep_inside_px")
    if margin is not None:
        lo, hi = margin + r, canvas - margin - r
        cx, cy = min(max(cx, lo), hi), min(max(cy, lo), hi)
    return cx, cy, r


def export(svg: str, out_pdf: Path, png_dpi: int = 200) -> None:
    import cairosvg

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_svg = out_pdf.with_suffix(".svg")
    out_svg.write_text(svg, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=str(out_pdf))
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(out_pdf.with_suffix(".png")),
                     dpi=png_dpi, background_color="white")
    print(f"wrote {out_pdf}  (+ .svg, .png)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--images", nargs="*", help="config の images を上書き")
    ap.add_argument("--out", help="config の output を上書き")
    ap.add_argument("--check", action="store_true", help="ファイルの有無だけ確認する")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    images = args.images or cfg["images"]
    svg = build_svg(cfg, images, check_only=args.check)
    if args.check:
        return
    export(svg, Path(args.out or cfg["output"]), cfg.get("png_dpi", 200))


if __name__ == "__main__":
    main()
