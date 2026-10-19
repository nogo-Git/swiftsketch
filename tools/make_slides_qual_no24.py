"""Qualitative slide figure without the n = 24 columns (5 columns x 2 rows).

Post-processing only, no text in any image. Source: the figure
outputs/slides_figures/qualitative_all_v2.png (tools/make_slides_figures_qual_all_v2.py,
commit 7806971) and its head zoom zoom_horse_8_head_v2.png. Rows horse_8
(seed 1) and airplane_3 (seed 0); columns input | ControlSketch n = 32 | 16 |
proposed n = 32 | 16. The cells are the same tiles as the v2 figure:
outputs/slides_candidates/vs_controlsketch/<image>_s<seed>/<column>.png (one
rectangle per row, 24 px margin, longer side 1024 px, sketches rendered from
final_svg.svg, stroke width 5.0 in 512 units). Each tile is padded with white
to a 1024 x 1024 square (centred) and resized with Lanczos to CELL x CELL.

Layout: total width WIDTH; the gaps keep the v2 ratios to the cell size (column
gap 40/600, ControlSketch-proposed gap twice that, row gap 30/600). The input
cells get the #BFBFBF frame of v2 (2 px at 600, scaled).

Writes into outputs/slides_mid2/qualitative_no24/ (new files only):
  qual_5col.png
  qual_5col_cells/<image>_<input|cs32|cs16|ours32|ours16>.png   the 10 cells
  zoom_head.png        horse_8 head, ControlSketch 16 | proposed 16, re-rendered
                       exactly as zoom_horse_8_head_v2.png and checked against it
  qual_5col_box.json   where the head square lies in the cs16 / ours16 cells
  check.json           the pixel checks against the v2 figure

Usage: python tools/make_slides_qual_no24.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_slides_candidates as cand  # noqa: E402
from make_slides_figures import FRAME, FRAME_W, ROW_H  # noqa: E402
from make_slides_figures_qual_all_v2 import (COL_GAP, GROUP_GAP, HEAD_BOX, ROW_GAP,  # noqa: E402
                                             ROWS, ZOOM_GAP)

SRC = ROOT / "outputs/slides_candidates/vs_controlsketch"
V2 = ROOT / "outputs/slides_figures"
OUT = ROOT / "outputs/slides_mid2/qualitative_no24"
WIDTH = 4400
TILE = 1024
COLUMNS = (            # (v2 file stem, short name, group)
    ("input", "input", None),
    ("controlsketch_n32", "cs32", "CS"),
    ("controlsketch_n16", "cs16", "CS"),
    ("proposed_n32", "ours32", "P"),
    ("proposed_n16", "ours16", "P"),
)
K_GAP, K_GROUP, K_ROW = COL_GAP / ROW_H, GROUP_GAP / ROW_H, ROW_GAP / ROW_H


def layout():
    n = len(COLUMNS)
    groups = sum(1 for a, b in zip(COLUMNS, COLUMNS[1:]) if a[2] and b[2] and a[2] != b[2])
    plain = n - 1 - groups
    cell = int((WIDTH) // (n + plain * K_GAP + groups * K_GROUP))
    gap, group_gap, row_gap = round(cell * K_GAP), round(cell * K_GROUP), round(cell * K_ROW)
    lefts, x = [], 0
    for c in range(n):
        lefts.append(x)
        if c + 1 < n:
            a, b = COLUMNS[c][2], COLUMNS[c + 1][2]
            x += cell + (group_gap if a and b and a != b else gap)
    return cell, gap, group_gap, row_gap, lefts


def square(tile):
    """tile padded with white to TILE x TILE, centred; returns it and the offset."""
    canvas = Image.new("RGB", (TILE, TILE), "white")
    off = ((TILE - tile.width) // 2, (TILE - tile.height) // 2)
    canvas.paste(tile, off)
    return canvas, off


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    cell, gap, group_gap, row_gap, lefts = layout()
    width = lefts[-1] + cell
    height = len(ROWS) * cell + (len(ROWS) - 1) * row_gap
    frame_w = max(FRAME_W, round(FRAME_W * cell / ROW_H))
    fig = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(fig)
    v2 = Image.open(V2 / "qualitative_all_v2.png").convert("RGB")
    v2_cells = json.loads((V2 / "qualitative_all_v2_cells.json").read_text(encoding="utf-8"))
    by_v2 = {(c["image"], c["column"]): c for c in v2_cells["cells"]}
    cells, checks, offsets = {}, [], {}
    for r, (image, seed) in enumerate(ROWS):
        y = r * (cell + row_gap)
        for c, (stem, short, group) in enumerate(COLUMNS):
            tile = Image.open(SRC / f"{image}_s{seed}" / f"{stem}.png").convert("RGB")
            sq, off = square(tile)
            offsets[(image, short)] = (off, tile.size)
            fig.paste(sq.resize((cell, cell), Image.LANCZOS), (lefts[c], y))
            if group is None:
                draw.rectangle([lefts[c], y, lefts[c] + cell - 1, y + cell - 1],
                               outline=FRAME, width=frame_w)
            cells[(image, short)] = (lefts[c], y)

            # Check against the v2 figure: its cell is this tile at 600 px high.
            ref = by_v2[(image, stem)]["image_rect"]
            v2_img = np.asarray(v2.crop((ref["x"], ref["y"], ref["x"] + ref["w"],
                                         ref["y"] + ref["h"]))).astype(int)
            remade = np.asarray(tile.resize((ref["w"], ref["h"]), Image.LANCZOS)).astype(int)
            k = cell / TILE   # this cell's content, brought to the v2 size
            content = sq.resize((cell, cell), Image.LANCZOS).crop(
                (round(off[0] * k), round(off[1] * k),
                 round((off[0] + tile.width) * k), round((off[1] + tile.height) * k)))
            back = np.asarray(content.resize((ref["w"], ref["h"]), Image.LANCZOS)).astype(int)
            checks.append({
                "image": image, "seed": seed, "column": short, "source": str(
                    (SRC / f"{image}_s{seed}" / f"{stem}.png").relative_to(ROOT)),
                "v2_image_rect": ref, "tile_size": list(tile.size),
                "v2_cell_equals_source_tile_at_v2_size": bool((v2_img == remade).all()),
                "v2_vs_source_max_abs_diff": int(np.abs(v2_img - remade).max()),
                "new_cell_resized_to_v2_size_max_abs_diff": int(np.abs(v2_img - back).max()),
                "new_cell_resized_to_v2_size_mean_abs_diff": round(float(np.abs(v2_img - back).mean()), 4),
                "new_cell_resized_to_v2_size_pixels_over_32": int((np.abs(v2_img - back).max(2) > 32).sum()),
            })

    OUT.mkdir(parents=True)
    (OUT / "qual_5col_cells").mkdir()
    fig.save(OUT / "qual_5col.png")
    for (image, short), (x, y) in cells.items():
        fig.crop((x, y, x + cell, y + cell)).save(OUT / "qual_5col_cells" / f"{image}_{short}.png")

    # Head zoom, re-rendered as make_slides_figures_qual_all_v2 does.
    entries, _ = cand.load_entries()
    image, seed = "horse_8", dict(ROWS)["horse_8"]
    runs = [Path(entries[(m, 16, seed)][image]["sketch_image"]).parent for m in ("CS", "P")]
    x0, y0, side = HEAD_BOX
    head = [cand.render_svg(run, (x0, y0, side, side), (1024, 1024)) for run in runs]
    zoom = Image.new("RGB", (2 * 1024 + ZOOM_GAP, 1024), "white")
    for i, tile in enumerate(head):
        zoom.paste(tile, (i * (1024 + ZOOM_GAP), 0))
    zoom.save(OUT / "zoom_head.png")
    old = np.asarray(Image.open(V2 / "zoom_horse_8_head_v2.png").convert("RGB")).astype(int)
    new = np.asarray(zoom).astype(int)
    zoom_check = {"reference": "outputs/slides_figures/zoom_horse_8_head_v2.png",
                  "same_size": old.shape == new.shape,
                  "differing_pixels": int((old != new).any(2).sum()) if old.shape == new.shape else None,
                  "runs": [str(r.relative_to(ROOT)) for r in runs]}

    # Where the head square lies in the cs16 / ours16 cells of qual_5col.png.
    sources = [entries[("P", 16, 0)][image]["reference_image"]] + \
        [entries[(m, n, seed)][image]["sketch_image"] for m in ("CS", "P") for n in cand.NS]
    box, size = cand.row_box([Image.open(p).convert("RGB") for p in sources])
    crops_v2 = json.loads((V2 / "zoom_crops_v2.json").read_text(encoding="utf-8"))
    assert [round(v, 3) for v in box] == crops_v2["zoom_horse_8_v2"]["row_rect_512"]
    k_tile = size[0] / box[2]
    boxes = {"figure": "qual_5col.png", "figure_size": [width, height], "cell_size": cell,
             "head_rect_512": [x0, y0, side, side], "row_rect_512": [round(v, 3) for v in box],
             "coordinates": "pixels of qual_5col.png (x right, y down): x, y, w, h; "
                            "fraction: relative to the cell (0-1, origin top-left of the cell)"}
    for short, label in (("cs16", "controlsketch_n16"), ("ours16", "proposed_n16")):
        (ox, oy), tile_size = offsets[(image, short)]
        assert tuple(tile_size) == tuple(size)
        k = cell / TILE
        bx = ((x0 - box[0]) * k_tile + ox) * k
        by = ((y0 - box[1]) * k_tile + oy) * k
        bs = side * k_tile * k
        cx, cy = cells[(image, short)]
        boxes[label] = {"cell": {"x": cx, "y": cy, "w": cell, "h": cell},
                        "box_px": [round(cx + bx, 1), round(cy + by, 1), round(bs, 1), round(bs, 1)],
                        "box_in_cell_px": [round(bx, 1), round(by, 1), round(bs, 1), round(bs, 1)],
                        "box_fraction": [round(bx / cell, 4), round(by / cell, 4),
                                         round(bs / cell, 4), round(bs / cell, 4)]}
    (OUT / "qual_5col_box.json").write_text(json.dumps(boxes, indent=2) + "\n", encoding="utf-8")
    report = {"layout": {"width": width, "height": height, "cell": cell, "column_gap": gap,
                         "group_gap": group_gap, "row_gap": row_gap, "lefts": lefts,
                         "input_frame_px": frame_w},
              "cells": checks, "zoom_head": zoom_check}
    (OUT / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["layout"]))
    for ch in checks:
        print(ch["image"], ch["column"], ch["v2_cell_equals_source_tile_at_v2_size"],
              ch["new_cell_resized_to_v2_size_max_abs_diff"],
              ch["new_cell_resized_to_v2_size_mean_abs_diff"],
              ch["new_cell_resized_to_v2_size_pixels_over_32"])
    print("zoom", zoom_check)
    print(json.dumps(boxes, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
