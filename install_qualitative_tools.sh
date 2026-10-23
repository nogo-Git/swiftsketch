#!/bin/bash
# 使い方: cd /home/takei/sketch/swiftsketch && bash install_qualitative_tools.sh
# （端末にこのファイルの中身をそのまま貼り付けて実行しても同じ）
set -e
mkdir -p paper/scripts paper/configs
if [ -e paper/QUALITATIVE_FIG.md ]; then echo 'skip (exists): paper/QUALITATIVE_FIG.md'; else cat > paper/QUALITATIVE_FIG.md <<'QUALEOF'
# 定性評価の図（fig:qualitative）の作り方

GPU サーバ側（リポジトリのルート）で実行する。Claude Code に渡す場合はこのファイルごと渡せばよい。

## 0. 配置

```
paper/scripts/make_qualitative.py    # 図を作る（SVG をベクタのまま合成 → PDF / PNG / SVG）
paper/scripts/select_qualitative.py  # ΔF4 で候補を並べ，コンタクトシートを作る
paper/configs/qualitative.yaml       # 設定（パスは仮。要書き換え）
```

依存：`pip install pyyaml cairosvg pillow`（日本語フォントは Noto Sans CJK JP を想定。`fc-list :lang=ja` で確認し，無ければ `font_family` を変更）

## 1. パスを合わせる

`qualitative.yaml` の `root`，`input_image`，`methods[].svg` を実際の出力構成に合わせる。

- 比較手法：`output_v2_kmeans/`（v2 フェーズ 4，現行コード，幾何損失なし）。**表 tab:quantitative と同じ run を使うこと**。フェーズ 4 の完了前に試すなら SDXL_normal（7 月）を一時的に指してよいが，最終版は v2 に差し替える
- 提案手法：`output_v2_d0b/`。seed 0 は「フェーズ 1 の 19 画像＋既存 run 31 画像」の組合せなので，画像によって置き場所が違う。画像ごとに置き場所が違う場合は `methods[].svg_overrides: {画像名: パターン}` で上書きするか，シンボリックリンクで 1 か所にまとめる
- 入力画像は，最適化に使った 512² 正規化済みのもの（対象の長辺 384 px）。SVG と座標が一致していることを確認する
- `*` を含むパターンは glob で解決し，ちょうど 1 件に一致しないとエラーになる

確認：

```
python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml --check
```

## 2. スコア CSV を作る

`select_qualitative.py` は縦持ちの CSV（`image,method,n,seed,F4`）を読む。`method` は `controlsketch` / `ours`。
既存の評価出力（`tools/measure_edge_prf.py` / `tools/eval_rerun_stage.sh` の結果）から `outputs/analysis/qualitative_scores.csv` に書き出す。

## 3. 候補を選ぶ

```
python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml --top 10 --per-class 1
```

- n = 16 の ΔF4（提案 − ControlSketch，全シード平均）の大きい順に表を出し，クラスが重ならない上位 10 枚のコンタクトシート `paper/fig/_qualitative_candidates.pdf` を作る
- `--per-class 2` で 1 クラス 2 枚まで，`--rank-n 24` で n = 24 の差で並べる
- 選ぶときの観点：差が**目で見て**分かる（顔・耳・車輪など部位名で言える），クラスが偏らない，4〜5 枚に絞る。ΔF4 が上位でも見た目の差が分かりにくいものは外す
- 限界を示す例（bicycle のスポーク，guitar の弦）を 1 行入れるかは本文 5.3 節の書き方と合わせて決める

## 4. 図を作る

`images` に選んだ画像を書き，必要なら `highlights` に丸印（512² のキャンバス座標）を書く。

```
python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml
```

出力：`paper/fig/qualitative.pdf`（本文用），`.png`（確認用），`.svg`（手直し用）。

- 既定は 7 列 × セル幅 22.5 mm で全幅約 166 mm（figure* の `\linewidth` に収まる）
- `crop` で余白を詰めている（対象が長辺 384 px で中央配置のため）。はみ出す画像があれば `null` に戻す
- 線幅は SVG の値（5.0）をそのまま使う（図 1 と同じ）
- **シードは両手法とも 0 に固定**（選り好みを避ける。キャプションにも書く）

## 5. LaTeX

```latex
\begin{figure*}[t]
    \centering
    \includegraphics[width=\linewidth]{fig/qualitative.pdf}
    \caption{ControlSketch~\cite{swiftsketch} と提案手法による生成結果の比較。
    左端は入力画像であり、各手法についてストローク数 $n = 32, 24, 16$ の結果を示す（いずれも乱数シード 0）。
    \todo{丸印の説明。例：ControlSketch では $n = 16$ でウサギの顔や耳の輪郭が失われる（丸印）のに対し、提案手法ではそれらが保持される。}}
    \label{fig:qualitative}
\end{figure*}
```
QUALEOF
fi
if [ -e paper/scripts/make_qualitative.py ]; then echo 'skip (exists): paper/scripts/make_qualitative.py'; else cat > paper/scripts/make_qualitative.py <<'QUALEOF'
#!/usr/bin/env python3
"""定性評価の図（図 fig:qualitative）を作る。

行 = 画像，列 = 入力画像 | 手法 A の n = 32, 24, 16 | 手法 B の n = 32, 24, 16。
各スケッチの SVG をベクタのまま 1 枚の SVG に合成し，PDF / PNG に変換する。
線幅は SVG（512^2）に書かれた値をそのまま使う（図1と同じ方針）。

使い方:
    python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml
    python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml --images rabbit_1 horse_3
    python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml --check   # パスの確認のみ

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
    total_h = header_h + len(images) * cell_h + (len(images) - 1) * rgap

    out: list[str] = []
    out.append(
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" '
        f'width="{total_w:.3f}pt" height="{total_h:.3f}pt" viewBox="0 0 {total_w:.3f} {total_h:.3f}">'
    )
    out.append(f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="white"/>')
    tstyle = f'font-family="{font}" font-size="{fs}" fill="black" text-anchor="middle"'

    # ---- header
    if header_h:
        y1 = fs * 1.15  # 1 段目のベースライン
        y2 = fs * 1.5 + fs * 1.15
        # 入力画像（2 段ぶんの中央）
        out.append(f'<text x="{rowlabel_w + cell_w / 2:.3f}" y="{(y1 + y2) / 2:.3f}" {tstyle}>'
                   f'{esc(cfg.get("input_label", "入力画像"))}</text>')
        for m in methods:
            xs = [c[2] for c in cols if c[0] == m["key"]]
            gx0, gx1 = xs[0], xs[-1] + cell_w
            out.append(f'<text x="{(gx0 + gx1) / 2:.3f}" y="{y1:.3f}" {tstyle}>{esc(m["label"])}</text>')
            ly = y1 + fs * 0.35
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
        y = header_h + r * (cell_h + rgap)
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
                            inner += (f'<circle cx="{h["cx"]}" cy="{h["cy"]}" r="{h["r"]}" fill="none" '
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
QUALEOF
fi
if [ -e paper/scripts/select_qualitative.py ]; then echo 'skip (exists): paper/scripts/select_qualitative.py'; else cat > paper/scripts/select_qualitative.py <<'QUALEOF'
#!/usr/bin/env python3
"""定性評価の図に載せる画像の候補を選ぶ。

画像ごとの F4 から「提案手法 − ControlSketch」の差を計算して並べ，
上位の候補（クラスの重複を制限）を表で出力し，同じレイアウトのコンタクトシートを作る。

入力のスコア CSV は縦持ち（1 行 = 1 run）:
    image,method,n,seed,F4
    rabbit_1,ours,16,0,0.612
    rabbit_1,controlsketch,16,0,0.431
    ...
method の値は config の methods[].key に合わせる。列名は config の selection.columns で変更できる。

使い方:
    python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml
    python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml --top 12 --per-class 2
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_qualitative import build_svg, class_of, export  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--per-class", type=int, default=1, help="1 クラスから採る最大枚数")
    ap.add_argument("--rank-n", type=int, default=None, help="この n の差で並べる（既定: n_list の最小）")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sel = cfg["selection"]
    col = {"image": "image", "method": "method", "n": "n", "seed": "seed", "score": "F4"}
    col.update(sel.get("columns", {}))
    a_key, b_key = sel["baseline"], sel["proposed"]
    rank_n = args.rank_n or min(cfg["n_list"])

    # (image, method, n) -> [scores over seeds]
    s: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    with open(sel["scores_csv"], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seeds = sel.get("seeds")
            if seeds is not None and int(row[col["seed"]]) not in seeds:
                continue
            s[(row[col["image"]], row[col["method"]], int(row[col["n"]]))].append(float(row[col["score"]]))

    images = sorted({k[0] for k in s})
    rows = []
    for im in images:
        d = {}
        for n in cfg["n_list"]:
            a, b = s.get((im, a_key, n)), s.get((im, b_key, n))
            if a and b:
                d[n] = (mean(a), mean(b), mean(b) - mean(a))
        if rank_n in d:
            rows.append((im, d))
    rows.sort(key=lambda r: -r[1][rank_n][2])

    hdr = f"{'image':<14}" + "".join(f"  ΔF4(n={n})" for n in cfg["n_list"]) + f"   CS(n={rank_n})  Ours(n={rank_n})"
    print(hdr)
    print("-" * len(hdr))
    for im, d in rows:
        print(f"{im:<14}" + "".join(f"  {d[n][2]:+9.3f}" if n in d else "        —" for n in cfg["n_list"])
              + f"   {d[rank_n][0]:.3f}     {d[rank_n][1]:.3f}")

    picked, per = [], defaultdict(int)
    for im, _ in rows:
        c = class_of(im)
        if per[c] < args.per_class:
            picked.append(im)
            per[c] += 1
        if len(picked) >= args.top:
            break
    print("\n候補（上位，クラス重複を制限）:", " ".join(picked))
    print("※ 図には差の大きさだけでなく，差が目で見て分かるもの・クラスの多様性・失敗例も考慮して選ぶこと")

    if not args.no_sheet:
        out = Path(sel.get("sheet_output", "paper/fig/_qualitative_candidates.pdf"))
        sheet_cfg = dict(cfg, row_labels=True)
        export(build_svg(sheet_cfg, picked), out, 120)


if __name__ == "__main__":
    main()
QUALEOF
fi
if [ -e paper/configs/qualitative.yaml ]; then echo 'skip (exists): paper/configs/qualitative.yaml'; else cat > paper/configs/qualitative.yaml <<'QUALEOF'
# 定性評価の図（fig:qualitative）の設定
# パスのプレースホルダ: {root} {image} {cls} {n} {seed}
# * を含むパターンは glob で解決する（ちょうど 1 件に一致する必要がある）
# ※ 下のパスは仮。リポジトリの実際の出力構成に合わせて書き換えること

root: /home/takei/sketch/swiftsketch

# 元の座標系（評価・図1と同じ）。input.png は 512x512、手法・n によらず同一
input_image: "{root}/output_v2_kmeans/KM_n16_s0/TODO/{image}/input.png"

methods:
  - key: controlsketch
    label: ControlSketch
    svg: "{root}/output_v2_kmeans/KM_n{n}_s{seed}/TODO/{image}/final_svg.svg"
    seed: 0
  - key: ours
    label: 提案手法
    svg: "{root}/output_v2_d0b/D0b_n{n}_s{seed}/TODO/{image}/final_svg.svg"
    seed: 0
    # seed 0 は「フェーズ 1 の 19 画像＋既存 run 31 画像」なので，置き場所が違う画像はここで上書き
    svg_overrides: {}
    # 値は文字列（全 n 共通）か，n ごとの辞書。例:
    #  rabbit_1:
    #    16: "{root}/output_stage1/D0b/.../{image}/final_svg.svg"
    #    24: "{root}/output_rerun_stage3_n/D0b/.../{image}/final_svg.svg"
    #    32: "{root}/output_rerun_stage4_n32/D0b/.../{image}/final_svg.svg"
    # YAML アンカー（&s1 / *s1）を使えば 31 画像ぶんを短く書ける

n_list: [32, 24, 16]

# 載せる画像（select_qualitative.py の候補から選ぶ）
images:
  - rabbit_1
  - horse_3
  - airplane_7
  - teapot_2
  - bicycle_2

canvas: 512
crop: null   # 元の座標系では対象の大きさが画像ごとに違うので全体を表示

# レイアウト（figure* の \linewidth ≒ 170 mm に収まるように）
cell_mm: 22.5
gap_mm: 0.8
group_gap_mm: 2.5
row_gap_mm: 0.8
font_family: "Noto Sans CJK JP"
font_size_pt: 8
input_label: 入力画像
row_labels: false
cell_border: true
png_dpi: 200

# 差の部分に印を付ける（チェックリスト A-23）。座標は 512^2 のキャンバス上
highlight_style: {color: "#d62728", width: 6.0, dash: null}
highlights: {}
#  rabbit_1:
#    - {method: controlsketch, n: 16, cx: 250, cy: 180, r: 70}
#    - {method: ours,          n: 16, cx: 250, cy: 180, r: 70}

output: paper/fig/qualitative.pdf

# 候補選び（select_qualitative.py）
selection:
  scores_csv: outputs/analysis/qualitative_scores.csv
  columns: {image: image, method: method, n: n, seed: seed, score: F4}
  baseline: controlsketch
  proposed: ours
  seeds: null          # null なら全シードの平均で並べる
  sheet_output: paper/fig/_qualitative_candidates.pdf
QUALEOF
fi
sha256sum -c <<'SUMEOF'
4bb454fa0ffb4bfc5bdac4677d0ad4c930c632935ee86d624bba6370c1f18deb  paper/QUALITATIVE_FIG.md
4a5d3eaea5d2da9b1f198e02a05baf5391214e833f939b6d4d21ca561deeaac4  paper/scripts/make_qualitative.py
fd90e60df385afa0c942c6b3d3092c265690d805eeeab5af334f27ed14b29d74  paper/scripts/select_qualitative.py
16e713aac121d4180ed5caadf56c65cd62c2ed0f5ea208cf4e7c7f224f43ad9e  paper/configs/qualitative.yaml
SUMEOF
echo 'OK: 4 files installed'
