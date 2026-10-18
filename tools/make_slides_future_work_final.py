"""Slide-ready crops for the interim presentation (future-work slide).

Post-processing only; no sketch is regenerated. Proposed method (D0b), seed 0.

guitar_7 (input, reference contour, output n = 32 and n = 16) and elephant_4
(input, output n = 16) are cut from one square per image: the smallest square
holding the foreground of every image of that set (non-white pixels of the
512 x 512 input, reference and outputs), plus 4 % of its side on each edge.
The square is shifted into the 512 x 512 canvas when it fits; otherwise it is
centred and the part outside the canvas is white. Each crop is 1024 x 1024.

- Sketches are re-rendered from final_svg.svg (already in the original frame)
  with the crop as the viewBox, so the strokes stay sharp; stroke parts
  outside the 512 canvas are blanked, as in final_sketch.png.
- The reference contour is re-rasterized from its pixel centres: every
  edge_mask pixel of reference_<key>.npz is mapped to the original frame (the
  inverse of make_review_c2c3_figure.to_original) and drawn as a disc whose
  radius matches reference_thick.png (one pixel of the mapping plus the 3 x 3
  dilation, about 3 px wide at 512), 4x supersampled.
- No input larger than 512 x 512 exists (make_sdxl_data.py stored the SDXL
  images at 512), so the input crop is upscaled from input.png with Lanczos.

Also writes guitar_7_panel_n{32,16}.png (input | reference | output, 32 px
gaps, no frame), elephant_4_output_n16_zoom.png (a fixed square of the output
re-rendered at 1024), crops.json with every crop square in 512-px input
coordinates, and contact_sheet.png. Existing files are never overwritten.

Usage: python tools/make_slides_future_work_final.py
"""

import csv
import io
import json
import re
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs/analysis/v2_d0b_s0_eval_inputs"
OUT = ROOT / "outputs/slides_future_work/final"
SIZE = 512
OUT_SIZE = 1024
MARGIN = 0.04
GAP = 32
SUPERSAMPLE = 4
INK = 250
# Square (x0, y0, side) in 512-px coordinates around the line through the face.
ELEPHANT_ZOOM = (148, 60, 160)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def entry(sample, n):
    with (INPUTS / f"D0b_n{n}_s0.csv").open(newline="", encoding="utf-8") as stream:
        rows = {r["sample_id"]: r for r in csv.DictReader(stream)}
    return rows[sample]


def run_of(sample, n):
    return Path(entry(sample, n)["sketch_image"]).parent


def render_svg(run, box=(0.0, 0.0, float(SIZE)), size=OUT_SIZE):
    """final_svg.svg rendered over the square box = (x0, y0, side) at size x size."""
    svg = (run / "final_svg.svg").read_text(encoding="utf-8")
    x0, y0, side = box
    head = re.search(r"<svg\b[^>]*>", svg)
    tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", head.group(0))
    tag = tag[:-1] + f' width="{size}" height="{size}" viewBox="{x0} {y0} {side} {side}">'
    svg = svg[:head.start()] + tag + svg[head.end():]
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size,
                           output_height=size, background_color="white")
    image = Image.open(io.BytesIO(png)).convert("RGB")
    # final_sketch.png clips the strokes to the 512 canvas; do the same.
    k = size / side
    inside = np.zeros((size, size), dtype=bool)
    left, top = int(round(-x0 * k)), int(round(-y0 * k))
    right, bottom = int(round((SIZE - x0) * k)), int(round((SIZE - y0) * k))
    inside[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)] = True
    array = np.asarray(image).copy()
    array[~inside] = 255
    return Image.fromarray(array)


def reference_points(run):
    """E pixel centres in the original frame (x, y) and the pixel pitch there."""
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run / "config.npy", allow_pickle=True).item()
    cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
    edge = np.load(cache / f"reference_{meta['reference_key']}.npz")["edge_mask"].astype(bool)
    height, width = edge.shape
    ys, xs = np.nonzero(edge)
    xr, yr = xs + 0.5, ys + 0.5
    if "scale_w" not in config:
        return np.stack([xr, yr], 1), 1.0, 1.0
    xo = (xr - width / 2) / config["scale_w"] + config["original_center_x"] * width
    yo = (yr - height / 2) / config["scale_h"] + config["original_center_y"] * height
    return np.stack([xo, yo], 1), 1.0 / config["scale_w"], 1.0 / config["scale_h"]


def render_reference(points, pitch, box=(0.0, 0.0, float(SIZE)), size=OUT_SIZE):
    """Discs at the E pixel centres, as wide as reference_thick.png, anti-aliased."""
    x0, y0, side = box
    grid = size * SUPERSAMPLE
    scale = grid / side
    # reference_thick.png: an E pixel covers `pitch` original px, dilated 1 px each side.
    radius = (0.5 * max(pitch) + 1.0) * scale
    seeds = np.ones((grid, grid), dtype=bool)
    gx = np.floor((points[:, 0] - x0) * scale).astype(int)
    gy = np.floor((points[:, 1] - y0) * scale).astype(int)
    keep = (gx >= 0) & (gx < grid) & (gy >= 0) & (gy < grid)
    seeds[gy[keep], gx[keep]] = False
    distance = distance_transform_edt(seeds)
    ink = np.clip(radius + 0.5 - distance, 0.0, 1.0)
    ink = ink.reshape(size, SUPERSAMPLE, size, SUPERSAMPLE).mean(axis=(1, 3))
    grey = np.round(255 * (1.0 - ink)).astype(np.uint8)
    return Image.fromarray(np.stack([grey] * 3, -1))


def crop_raster(image, box, size=OUT_SIZE):
    """Lanczos crop of a 512-px image over box; white outside the canvas."""
    x0, y0, side = box
    pad = int(np.ceil(side))
    canvas = Image.new("RGB", (image.width + 2 * pad, image.height + 2 * pad), "white")
    canvas.paste(image, (pad, pad))
    return canvas.resize((size, size), Image.LANCZOS,
                         box=(x0 + pad, y0 + pad, x0 + pad + side, y0 + pad + side))


def foreground_box(images):
    """Smallest square over the non-white pixels of all images, plus the margin."""
    ink = np.zeros((SIZE, SIZE), dtype=bool)
    for image in images:
        ink |= np.asarray(image.convert("L")) < INK
    ys, xs = np.nonzero(ink)
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(right - left, bottom - top) * (1 + 2 * MARGIN)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0, y0 = cx - side / 2, cy - side / 2
    if side <= SIZE:
        x0 = min(max(x0, 0.0), SIZE - side)
        y0 = min(max(y0, 0.0), SIZE - side)
    return (float(x0), float(y0), float(side)), (int(left), int(top), int(right), int(bottom))


def panel(tiles):
    image = Image.new("RGB", (len(tiles) * OUT_SIZE + (len(tiles) - 1) * GAP, OUT_SIZE), "white")
    for c, tile in enumerate(tiles):
        image.paste(tile, (c * (OUT_SIZE + GAP), 0))
    return image


def save_new(image, name, written):
    path = OUT / name
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    image.save(path)
    written.append(path)


def contact_sheet(paths, tile=320, cols=4):
    font = ImageFont.truetype(FONT, 14)
    label_h = 22
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tile + 12) + 12, rows * (tile + label_h + 12) + 12), "white")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((tile, tile), Image.LANCZOS)
        x = 12 + (i % cols) * (tile + 12)
        y = 12 + (i // cols) * (tile + label_h + 12)
        draw.text((x, y), path.name, fill="black", font=font)
        sheet.paste(image, (x, y + label_h))
        draw.rectangle([x - 1, y + label_h - 1, x + image.width, y + label_h + image.height],
                       outline=(200, 200, 200))
    return sheet


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    OUT.mkdir(parents=True)
    written, crops = [], {}

    # 1. guitar_7: one square over input, reference, n = 32 and n = 16.
    runs = {n: run_of("guitar_7", n) for n in (16, 32)}
    inp = Image.open(entry("guitar_7", 16)["reference_image"]).convert("RGB")
    points, pitch = reference_points(runs[32])[0], reference_points(runs[32])[1:]
    points16 = reference_points(runs[16])[0]
    if not np.allclose(points, points16):
        raise SystemExit("guitar_7: reference differs between n = 16 and n = 32")
    full = [inp, render_reference(points, pitch, size=SIZE)] + \
           [render_svg(runs[n], size=SIZE) for n in (32, 16)]
    box, bbox = foreground_box(full)
    crops["guitar_7"] = {"square_x0_y0_side": box, "foreground_bbox_l_t_r_b": bbox}
    tiles = {"input": crop_raster(inp, box), "reference": render_reference(points, pitch, box),
             "output_n32": render_svg(runs[32], box), "output_n16": render_svg(runs[16], box)}
    for name, tile in tiles.items():
        save_new(tile, f"guitar_7_{name}.png", written)
    for n in (32, 16):
        save_new(panel([tiles["input"], tiles["reference"], tiles[f"output_n{n}"]]),
                 f"guitar_7_panel_n{n}.png", written)

    # 2. elephant_4, n = 16: input and output, then the zoom of the output.
    run = run_of("elephant_4", 16)
    inp = Image.open(entry("elephant_4", 16)["reference_image"]).convert("RGB")
    box, bbox = foreground_box([inp, render_svg(run, size=SIZE)])
    crops["elephant_4"] = {"square_x0_y0_side": box, "foreground_bbox_l_t_r_b": bbox}
    save_new(crop_raster(inp, box), "elephant_4_input.png", written)
    save_new(render_svg(run, box), "elephant_4_output_n16.png", written)
    zoom = tuple(float(v) for v in ELEPHANT_ZOOM)
    save_new(render_svg(run, zoom), "elephant_4_output_n16_zoom.png", written)
    x0, y0, side = box
    k = OUT_SIZE / side
    crops["elephant_4_zoom"] = {
        "square_x0_y0_side": zoom,
        "in_elephant_4_output_n16_png_x0_y0_side": (
            (zoom[0] - x0) * k, (zoom[1] - y0) * k, zoom[2] * k),
    }

    path = OUT / "crops.json"
    path.write_text(json.dumps({"coordinates": "pixels of the 512 x 512 input/output "
                                "(x right, y down); side is the square's edge",
                                **crops}, indent=2) + "\n", encoding="utf-8")
    written.append(path)
    save_new(contact_sheet([p for p in written if p.suffix == ".png"]), "contact_sheet.png",
             written)
    for p in written:
        print(p.relative_to(ROOT))
    print(json.dumps(crops, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
