"""Slide figures for the interim presentation, from outputs/slides_candidates/.

Post-processing only; the per-row crops of tools/make_slides_candidates.py
(commit 5c953b9, shared rectangle per row with a 24 px margin) are reused as
they are. Layout: every row 600 px high, every column as wide as its widest
image at that height; each image is shrunk to fit its cell with the aspect
ratio kept and centred. 40 px between columns, 30 px between rows. Drawing
cells get a 2 px #BFBFBF frame on the cell edge; input cells have none.

For each figure writes <name>.png (no text), <name>_caption.png (Japanese
column captions under the last row, about 6 % of the row height) and
<name>_cells.json (pixel rectangles of every cell and of the image inside
it; identical in both versions, the caption version only adds a band at the
bottom). Also contact_sheet.png. Existing files are never overwritten.

The Noto Sans CJK font is installed on npalgpu02, not on every host; pass
--font if it lives elsewhere.

Usage: python tools/make_slides_figures.py [--font PATH]
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs/slides_candidates"
OUT = ROOT / "outputs/slides_figures"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
ROW_H = 600
COL_GAP = 40
ROW_GAP = 30
FRAME = (0xBF, 0xBF, 0xBF)
FRAME_W = 2
CAPTION_SIZE = round(0.06 * ROW_H)
CAPTION_TOP = 20     # space between the last row and the caption text
CAPTION_BOTTOM = 16

VS = "vs_controlsketch"
# name: (rows (folder, image, seed), columns (file stem, caption, framed))
FIGURES = {
    "qualitative_n16": (
        [(VS, "horse_8", 1), (VS, "flower_5", 0), (VS, "airplane_3", 0)],
        [("input", "入力画像", False), ("controlsketch_n16", "ControlSketch", True),
         ("proposed_n16", "提案手法", True)]),
    "problem": (
        [(VS, "horse_8", 1), (VS, "airplane_3", 0)],
        [("input", "入力画像", False), ("controlsketch_n32", "32 本", True),
         ("controlsketch_n16", "16 本", True)]),
    "purpose": (
        [(VS, "horse_8", 1), (VS, "airplane_3", 0)],
        [("input", "入力画像", False), ("controlsketch_n16", "既存手法", True),
         ("proposed_n16", "提案手法", True)]),
    "simplicity": (
        [("simplicity", "guitar_3", 0), ("simplicity", "airplane_0", 1)],
        [("proposed_n32", "32 本", True), ("proposed_n24", "24 本", True),
         ("proposed_n16", "16 本", True)]),
}


def rect(x, y, w, h):
    return {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}


def build(rows, columns, font):
    images = [[Image.open(SRC / folder / f"{image}_s{seed}" / f"{stem}.png").convert("RGB")
               for stem, _, _ in columns] for folder, image, seed in rows]
    widths = [max(round(row[c].width * ROW_H / row[c].height) for row in images)
              for c in range(len(columns))]
    width = sum(widths) + COL_GAP * (len(columns) - 1)
    height = len(rows) * ROW_H + ROW_GAP * (len(rows) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    cells = []
    for r, ((folder, image, seed), row) in enumerate(zip(rows, images)):
        y = r * (ROW_H + ROW_GAP)
        x = 0
        for c, ((stem, caption, framed), picture) in enumerate(zip(columns, row)):
            scale = min(widths[c] / picture.width, ROW_H / picture.height)
            w, h = round(picture.width * scale), round(picture.height * scale)
            px, py = x + (widths[c] - w) // 2, y + (ROW_H - h) // 2
            canvas.paste(picture.resize((w, h), Image.LANCZOS), (px, py))
            if framed:
                draw.rectangle([x, y, x + widths[c] - 1, y + ROW_H - 1], outline=FRAME,
                               width=FRAME_W)
            cells.append({"row": r, "col": c, "image": image, "seed": seed,
                          "column": stem, "caption": caption, "framed": framed,
                          "source": str((SRC / folder / f"{image}_s{seed}" / f"{stem}.png")
                                        .relative_to(ROOT)),
                          "cell": rect(x, y, widths[c], ROW_H),
                          "image_rect": rect(px, py, w, h)})
            x += widths[c] + COL_GAP

    band = CAPTION_TOP + CAPTION_SIZE + CAPTION_BOTTOM
    captioned = Image.new("RGB", (width, height + band), "white")
    captioned.paste(canvas, (0, 0))
    draw = ImageDraw.Draw(captioned)
    captions, x = [], 0
    for c, (_, caption, _) in enumerate(columns):
        left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
        tx = x + (widths[c] - (right - left)) / 2 - left
        ty = height + CAPTION_TOP - top
        draw.text((tx, ty), caption, fill="black", font=font)
        captions.append({"col": c, "text": caption,
                         "bbox": rect(tx + left, ty + top, right - left, bottom - top)})
        x += widths[c] + COL_GAP
    layout = {"canvas": {"w": width, "h": height},
              "caption_canvas": {"w": width, "h": height + band},
              "row_height": ROW_H, "column_widths": widths, "column_gap": COL_GAP,
              "row_gap": ROW_GAP, "caption_font_px": CAPTION_SIZE,
              "coordinates": "pixels, origin top-left; identical in <name>.png and "
                             "<name>_caption.png",
              "cells": cells, "captions": captions}
    return canvas, captioned, layout


def save_new(path, write, written):
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    write(path)
    written.append(path)


def contact_sheet(paths, font, width=1600, gap=40):
    tiles = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        tiles.append((path.name, image.resize((width, round(image.height * width / image.width)),
                                              Image.LANCZOS)))
    label_h = 44
    sheet = Image.new("RGB", (width + 2 * gap,
                              sum(t.height + label_h + gap for _, t in tiles) + gap), "white")
    draw = ImageDraw.Draw(sheet)
    y = gap
    for name, tile in tiles:
        draw.text((gap, y), name, fill="black", font=font)
        sheet.paste(tile, (gap, y + label_h))
        draw.rectangle([gap - 1, y + label_h - 1, gap + tile.width, y + label_h + tile.height],
                       outline=(120, 120, 120))
        y += tile.height + label_h + gap
    return sheet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default=FONT)
    args = parser.parse_args(argv)
    if not Path(args.font).exists():
        parser.error(f"font not found: {args.font}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    font = ImageFont.truetype(args.font, CAPTION_SIZE)
    OUT.mkdir(parents=True)
    written, captioned_paths = [], []
    for name, (rows, columns) in FIGURES.items():
        plain, captioned, layout = build(rows, columns, font)
        save_new(OUT / f"{name}.png", plain.save, written)
        save_new(OUT / f"{name}_caption.png", captioned.save, written)
        captioned_paths.append(OUT / f"{name}_caption.png")
        save_new(OUT / f"{name}_cells.json",
                 lambda p: p.write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8"), written)
        print(f"{name}: {layout['canvas']['w']} x {layout['canvas']['h']} "
              f"(caption {layout['caption_canvas']['h']}), columns {layout['column_widths']}")
    save_new(OUT / "contact_sheet.png",
             contact_sheet(captioned_paths, ImageFont.truetype(args.font, 28)).save, written)
    for path in written:
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
