"""Qualitative slide figure with every stroke count, and zoomed pairs (v2).

v2 of tools/make_slides_figures_qual_all.py: airplane_3 (seed 0) instead of
flower_5, and the frame on the input cells only (no frame on any sketch).
Every output name carries _v2; the v1 files are left as they are.

Post-processing only. Writes into outputs/slides_figures/ (new files only):

qualitative_all_v2.png / _caption.png / _cells.json
  rows horse_8 (seed 1), airplane_3 (seed 0); columns input | ControlSketch
  n = 32, 24, 16 | proposed n = 32, 24, 16, from outputs/slides_candidates/
  vs_controlsketch (commit 5c953b9). Layout as tools/make_slides_figures.py
  (600 px rows, 40 px column gap, 30 px row gap), with the 2 px #BFBFBF frame
  on the input cells only, with 80 px between the ControlSketch and the proposed
  columns. Caption: one line per column, then the method names centred under
  their three columns.

zoom_<image>_v2.png / _caption.png
  ControlSketch n = 16 and proposed n = 16 side by side (60 px apart), each
  re-rendered from final_svg.svg over the same row rectangle as
  slides_candidates, longer side 1024 px, without a frame. The caption
  version adds "ControlSketch (16 本)" / "提案手法 (16 本)" under the images.

zoom_horse_8_head_v2.png / _caption.png
  the same pair over a fixed square around the head and neck (HEAD_BOX, in
  512-px input coordinates), 1024 x 1024 each. zoom_crops_v2.json records every
  rectangle used, and where the head square lies in zoom_horse_8_v2.png.

The Noto Sans CJK font is installed on npalgpu02; pass --font elsewhere.

Usage: python tools/make_slides_figures_qual_all_v2.py [--font PATH]
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_slides_candidates as cand  # noqa: E402
from make_slides_figures import (CAPTION_BOTTOM, CAPTION_SIZE, CAPTION_TOP, COL_GAP,  # noqa: E402
                                 FONT, FRAME, FRAME_W, OUT, ROW_GAP, ROW_H, SRC, rect)

GROUP_GAP = 80
LINE_GAP = 14          # between the two caption lines
ZOOM_GAP = 60
ROWS = (("horse_8", 1), ("airplane_3", 0))
COLUMNS = (            # (file stem, caption, framed, group)
    ("input", "入力画像", True, None),
    ("controlsketch_n32", "32 本", False, "ControlSketch"),
    ("controlsketch_n24", "24 本", False, "ControlSketch"),
    ("controlsketch_n16", "16 本", False, "ControlSketch"),
    ("proposed_n32", "32 本", False, "提案手法"),
    ("proposed_n24", "24 本", False, "提案手法"),
    ("proposed_n16", "16 本", False, "提案手法"),
)
# Head and neck of horse_8, seed 1: (x0, y0, side) in 512-px input coordinates,
# inside the row rectangle of zoom_horse_8_v2.png.
HEAD_BOX = (88.0, 56.0, 272.0)
ZOOM_CAPTIONS = ("ControlSketch (16 本)", "提案手法 (16 本)")


def check_new(*paths):
    for path in paths:
        if path.exists():
            raise SystemExit(f"{path} exists; not overwriting")


def qualitative_all(font):
    images = [[Image.open(SRC / "vs_controlsketch" / f"{image}_s{seed}" / f"{stem}.png")
               .convert("RGB") for stem, *_ in COLUMNS] for image, seed in ROWS]
    widths = [max(round(row[c].width * ROW_H / row[c].height) for row in images)
              for c in range(len(COLUMNS))]
    lefts, x = [], 0
    for c in range(len(COLUMNS)):
        lefts.append(x)
        gap = GROUP_GAP if c + 1 < len(COLUMNS) and COLUMNS[c][3] != COLUMNS[c + 1][3] \
            and COLUMNS[c][3] is not None else COL_GAP
        x += widths[c] + gap
    width = lefts[-1] + widths[-1]
    height = len(ROWS) * ROW_H + ROW_GAP * (len(ROWS) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    cells = []
    for r, ((image, seed), row) in enumerate(zip(ROWS, images)):
        y = r * (ROW_H + ROW_GAP)
        for c, ((stem, caption, framed, group), picture) in enumerate(zip(COLUMNS, row)):
            scale = min(widths[c] / picture.width, ROW_H / picture.height)
            w, h = round(picture.width * scale), round(picture.height * scale)
            px, py = lefts[c] + (widths[c] - w) // 2, y + (ROW_H - h) // 2
            canvas.paste(picture.resize((w, h), Image.LANCZOS), (px, py))
            if framed:
                draw.rectangle([lefts[c], y, lefts[c] + widths[c] - 1, y + ROW_H - 1],
                               outline=FRAME, width=FRAME_W)
            cells.append({"row": r, "col": c, "image": image, "seed": seed, "column": stem,
                          "caption": caption, "group": group, "framed": framed,
                          "source": str((SRC / "vs_controlsketch" / f"{image}_s{seed}"
                                         / f"{stem}.png").relative_to(ROOT)),
                          "cell": rect(lefts[c], y, widths[c], ROW_H),
                          "image_rect": rect(px, py, w, h)})

    line2_top = CAPTION_TOP + CAPTION_SIZE + LINE_GAP
    band = line2_top + CAPTION_SIZE + CAPTION_BOTTOM
    captioned = Image.new("RGB", (width, height + band), "white")
    captioned.paste(canvas, (0, 0))
    draw = ImageDraw.Draw(captioned)
    captions = []

    def centred(text, left, span, top, line):
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tx, ty = left + (span - (r - l)) / 2 - l, height + top - t
        draw.text((tx, ty), text, fill="black", font=font)
        captions.append({"line": line, "text": text,
                         "bbox": rect(tx + l, ty + t, r - l, b - t)})

    for c, (_, caption, _, _) in enumerate(COLUMNS):
        centred(caption, lefts[c], widths[c], CAPTION_TOP, 1)
    for group in dict.fromkeys(g for *_, g in COLUMNS if g):
        cols = [c for c, (*_, g) in enumerate(COLUMNS) if g == group]
        left = lefts[cols[0]]
        centred(group, left, lefts[cols[-1]] + widths[cols[-1]] - left, line2_top, 2)
    layout = {"canvas": {"w": width, "h": height},
              "caption_canvas": {"w": width, "h": height + band},
              "row_height": ROW_H, "column_widths": widths, "column_lefts": lefts,
              "column_gap": COL_GAP, "group_gap": GROUP_GAP, "row_gap": ROW_GAP,
              "caption_font_px": CAPTION_SIZE,
              "coordinates": "pixels, origin top-left; identical in qualitative_all_v2.png "
                             "and qualitative_all_v2_caption.png",
              "cells": cells, "captions": captions}
    return canvas, captioned, layout


def pair(tiles, font):
    width = sum(t.width for t in tiles) + ZOOM_GAP * (len(tiles) - 1)
    height = max(t.height for t in tiles)
    plain = Image.new("RGB", (width, height), "white")
    x, lefts = 0, []
    for tile in tiles:
        lefts.append(x)
        plain.paste(tile, (x, (height - tile.height) // 2))
        x += tile.width + ZOOM_GAP
    size = round(0.06 * height)
    zoom_font = font.font_variant(size=size)
    top, bottom = round(size * 0.55), round(size * 0.45)
    captioned = Image.new("RGB", (width, height + top + size + bottom), "white")
    captioned.paste(plain, (0, 0))
    draw = ImageDraw.Draw(captioned)
    for left, tile, text in zip(lefts, tiles, ZOOM_CAPTIONS):
        l, t, r, b = draw.textbbox((0, 0), text, font=zoom_font)
        draw.text((left + (tile.width - (r - l)) / 2 - l, height + top - t), text,
                  fill="black", font=zoom_font)
    return plain, captioned, lefts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default=FONT)
    args = parser.parse_args(argv)
    if not Path(args.font).exists():
        parser.error(f"font not found: {args.font}")
    font = ImageFont.truetype(args.font, CAPTION_SIZE)
    names = ["qualitative_all_v2.png", "qualitative_all_v2_caption.png",
             "qualitative_all_v2_cells.json", "zoom_crops_v2.json"]
    for image, _ in ROWS:
        names += [f"zoom_{image}_v2.png", f"zoom_{image}_v2_caption.png"]
    names += ["zoom_horse_8_head_v2.png", "zoom_horse_8_head_v2_caption.png"]
    check_new(*(OUT / n for n in names))
    written = []

    plain, captioned, layout = qualitative_all(font)
    plain.save(OUT / "qualitative_all_v2.png")
    captioned.save(OUT / "qualitative_all_v2_caption.png")
    (OUT / "qualitative_all_v2_cells.json").write_text(
        json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    written += names[:3]
    print(f"qualitative_all_v2: {layout['canvas']['w']} x {layout['canvas']['h']} "
          f"(caption {layout['caption_canvas']['h']}), columns {layout['column_widths']}")

    entries, _ = cand.load_entries()
    crops = {"coordinates": "512 x 512 input/output pixels (x right, y down): x0, y0, w, h; "
                            "zoom images: pixels of the written PNG"}
    for image, seed in ROWS:
        # The row rectangle of make_slides_candidates (all seven images of the row).
        sources = [entries[("P", 16, 0)][image]["reference_image"]] + \
            [entries[(c, n, seed)][image]["sketch_image"] for c in ("CS", "P") for n in cand.NS]
        box, size = cand.row_box([Image.open(p).convert("RGB") for p in sources])
        runs = [Path(entries[(c, 16, seed)][image]["sketch_image"]).parent for c in ("CS", "P")]
        tiles = [cand.render_svg(run, box, size) for run in runs]
        plain, captioned, lefts = pair(tiles, font)
        plain.save(OUT / f"zoom_{image}_v2.png")
        captioned.save(OUT / f"zoom_{image}_v2_caption.png")
        written += [f"zoom_{image}_v2.png", f"zoom_{image}_v2_caption.png"]
        crops[f"zoom_{image}_v2"] = {"seed": seed, "row_rect_512": [round(v, 3) for v in box],
                                  "image_size": list(size), "image_lefts": lefts,
                                  "runs": [str(r.relative_to(ROOT)) for r in runs]}
        if image == "horse_8":
            x0, y0, side = HEAD_BOX
            head = [cand.render_svg(run, (x0, y0, side, side), (1024, 1024)) for run in runs]
            plain, captioned, head_lefts = pair(head, font)
            plain.save(OUT / "zoom_horse_8_head_v2.png")
            captioned.save(OUT / "zoom_horse_8_head_v2_caption.png")
            written += ["zoom_horse_8_head_v2.png", "zoom_horse_8_head_v2_caption.png"]
            k = size[0] / box[2]
            crops["zoom_horse_8_head_v2"] = {
                "seed": seed, "head_rect_512": [x0, y0, side, side],
                "image_size": [1024, 1024], "image_lefts": head_lefts,
                "head_rect_in_each_image_of_zoom_horse_8_v2": [
                    round((x0 - box[0]) * k, 1), round((y0 - box[1]) * k, 1),
                    round(side * k, 1), round(side * k, 1)],
                "zoom_horse_8_v2_image_lefts": lefts}
    (OUT / "zoom_crops_v2.json").write_text(json.dumps(crops, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    written.append("zoom_crops_v2.json")
    for name in written:
        print((OUT / name).relative_to(ROOT))
    print(json.dumps(crops, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
