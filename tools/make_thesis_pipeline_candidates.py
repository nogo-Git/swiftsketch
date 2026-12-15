#!/usr/bin/env python3
"""3.2 節の流れ図の例の候補を並べた確認用の PNG（outputs/thesis_figs/pipeline_candidates.png）。

候補ごとに 1 列：入力画像と最適化後のスケッチ（final_svg.svg）を，流れ図と同じ切り出し
（元画像の前景マスクの外接矩形 ＋ 14 px を正方形に広げる）で並べ，配分（meta.json）と選んだ理由を添える。
主表の V2・乱数 0 の既存の run を読むだけ（GPU なし）。

使い方:
    python tools/make_thesis_pipeline_candidates.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "thesis_figs" / "pipeline_candidates.png"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CANDIDATES = [
    ("horse_8", 16, ["外形の内側：eyes（輪郭 36 px のうち 35 px が残る）、",
                     "外形に重なる：ears（94 px のうち 14 px）・mouth（65 px のうち 17 px）",
                     "要素 9 つに 8 本なので interior の比の順に 1 本ずつ配り、",
                     "比が最も小さい hooves（24 / 175 px）が 0 本",
                     "頭・首・背・脚が少ない線で読める"]),
    ("rabbit_5", 24, ["外形の内側：eyes（103 px のうち 102 px）・nose、外形に重なる：ears（631 px のうち 67 px）",
                      "12 本を 8 要素に：1 本ずつの後の余り 4 本が表の順に",
                      "head・ears・eyes・nose へ（n = 16 は全要素 1 本）",
                      "耳・目・鼻・口が線の絡まりなく描かれる"]),
    ("elephant_5", 16, ["外形の内側：eye（126 px のうち 124 px）・tusks、外形に重なる：ears（1,345 px のうち 552 px）",
                        "8 要素に 1 本ずつ（0 本・余りなし）",
                        "mouth は tusks とマスクが重なり重複として除かれる",
                        "耳・頭・鼻の形がすっきり読める（脚に少し重なり）"]),
]
CELL = 360
MARGIN = 14


def run_dir(image: str, n: int) -> Path:
    cls = image.rsplit("_", 1)[0]
    return ROOT / f"outputs/main_v2/runs/V2_n{n}_s0/{cls}/{image}/{image}_{n}_strokes_V2_n{n}_s0"


def crop_box(image: str) -> tuple[int, int, int, int]:
    cls = image.rsplit("_", 1)[0]
    mask = np.load(ROOT / "SDXL_samples" / cls / f"{image}.npz", allow_pickle=True)["mask"] > 0
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min() - MARGIN, xs.max() + MARGIN, ys.min() - MARGIN, ys.max() + MARGIN
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)


def padded_crop(im: Image.Image, box) -> Image.Image:
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
    canvas.paste(im, (-box[0], -box[1]))
    return canvas.resize((CELL, CELL), Image.LANCZOS)


def main() -> None:
    font = ImageFont.truetype(FONT, 17, index=0)
    small = ImageFont.truetype(FONT, 14, index=0)
    text_h = 190
    sheet = Image.new("RGB", (len(CANDIDATES) * (CELL + 20) + 20, 40 + 2 * (CELL + 10) + text_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (image, n, reasons) in enumerate(CANDIDATES):
        run = run_dir(image, n)
        meta = json.loads((run / "meta.json").read_text())
        box = crop_box(image)
        inp = padded_crop(Image.open(run / "input.png").convert("RGB"), box)
        png = cairosvg.svg2png(url=str(run / "final_svg.svg"), output_width=512, output_height=512,
                               background_color="white")
        fin = padded_crop(Image.open(io.BytesIO(png)).convert("RGB"), box)
        x = 20 + i * (CELL + 20)
        draw.text((x, 8), f"{image}（V2・n = {n}・乱数 0）", font=font, fill="black")
        for j, cell in enumerate((inp, fin)):
            y = 40 + j * (CELL + 10)
            sheet.paste(cell, (x, y))
            draw.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=(170, 170, 170))
        alloc = "・".join(f"{p['name']} {p['n_strokes']}" for p in meta["effective_parts"])
        y = 40 + 2 * (CELL + 10)
        lines = [f"配分：{alloc}"] + reasons
        wrapped = []
        for ln in lines:  # 幅で折り返す
            cur = ""
            for ch in ln:
                if draw.textlength(cur + ch, font=small) > CELL:
                    wrapped.append(cur)
                    cur = ch
                else:
                    cur += ch
            wrapped.append(cur)
        for k, ln in enumerate(wrapped):
            draw.text((x, y + k * 18), ln, font=small, fill="black")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise FileExistsError(OUT)
    sheet.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
