"""Figure: D0b at n = 16, seed 0, across the outline budget ratio beta.

Rows are images, columns are the reference and beta = 0.50 / 0.35 / 0.20
(8 / 6 / 3 outline strokes out of 16). beta = 0.50 is the stage-1 D0b run.

With --color, strokes are coloured by the role they were given at
initialisation: outline black, element blue. The role is read from
final_svg_semantic_parts.svg, which the run writes with each final path in its
initialisation part colour (the part list follows the paths through the
attention re-sort), and the geometry is identical to final_svg.svg. The
recoloured SVG is rasterised with diffvg exactly as final_sketch.png is, so it
must run in the sketch environment.
"""

import argparse
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont
import pydiffvg
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_n_grid_figure import (  # noqa: E402
    CELL, FONT, GAP, HEADER_H, RUNS, centered_text,
    load_cell, paste_framed)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/analysis/figure_beta"
N = 16
# label, output root, condition directory
BETAS = (
    ("0.50", "output_stage1", "D0b"),
    ("0.35", "output_stage2_beta", "D0b_b035"),
    ("0.20", "output_stage2_beta", "D0b_b020"),
)
# semantic_colors.PART_COLORS_RGBA["outline"] = 0.05 grey, written as 12.
OUTLINE_STROKE = 'stroke="rgb(12, 12, 12)"'
OUTLINE_RGB = (0, 0, 0)
ELEMENT_RGB = (30, 100, 230)
LEGEND_H = 48


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="image ids, e.g. fish_9")
    parser.add_argument("--color", action="store_true")
    parser.add_argument("--output", default=None)
    return parser


def run_dir(root, condition, image_id):
    object_name = image_id.rsplit("_", 1)[0]
    return (RUNS / root / condition / object_name / image_id
            / f"{image_id}_{N}_strokes_{condition}")


def recolor(svg_text):
    """Return (svg, outline count) with outline paths black, the rest blue."""
    outline = 0

    def repl(match):
        nonlocal outline
        is_outline = OUTLINE_STROKE in match.group(0)
        outline += is_outline
        rgb = OUTLINE_RGB if is_outline else ELEMENT_RGB
        return re.sub(r'stroke="rgb\([^)]*\)"',
                      'stroke="rgb({}, {}, {})"'.format(*rgb), match.group(0))

    return re.sub(r"<path [^>]*/>", repl, svg_text), outline


def render_svg(path):
    width, height, shapes, groups = pydiffvg.svg_to_scene(str(path))
    scene = pydiffvg.RenderFunction.serialize_scene(width, height, shapes, groups)
    img = pydiffvg.RenderFunction.apply(width, height, 2, 2, 0, None, *scene)
    img = img[:, :, 3:4] * img[:, :, :3] + (1 - img[:, :, 3:4])
    return Image.fromarray((img.cpu().numpy() * 255).astype("uint8"), "RGB")


def sketch_cell(directory, color, scratch):
    semantic = (directory / "final_svg_semantic_parts.svg").read_text()
    total = semantic.count("<path ")
    svg, outline = recolor(semantic)
    if not color:
        return load_cell(directory / "final_sketch.png"), outline, total
    scratch.write_text(svg)
    return render_svg(scratch), outline, total


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    pydiffvg.set_use_gpu(False)
    pydiffvg.set_device(torch.device("cpu"))
    font = ImageFont.truetype(FONT, 30, index=0)
    small = ImageFont.truetype(FONT, 26, index=0)
    output = Path(args.output) if args.output else (
        DEFAULT_OUTPUT_DIR / ("beta_grid_color.png" if args.color
                              else "beta_grid.png"))
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.parent / ".recolor_tmp.svg"

    columns = 1 + len(BETAS)
    # Image ids are wider than the n-grid's "n = 16" labels; size to fit.
    label_w = max(int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(
        image_id, font=small)) for image_id in args.images) + 2 * GAP
    grid_x = label_w + GAP
    width = grid_x + columns * CELL + (columns - 1) * GAP + GAP
    grid_h = len(args.images) * CELL + (len(args.images) - 1) * GAP
    height = HEADER_H + grid_h + (LEGEND_H if args.color else GAP)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    outline_counts = {}
    for row, image_id in enumerate(args.images):
        y = HEADER_H + row * (CELL + GAP)
        centered_text(draw, (0, y, label_w, y + CELL), image_id, small)
        reference = run_dir(*BETAS[0][1:], image_id) / "input.png"
        paste_framed(canvas, load_cell(reference), grid_x, y)
        for col, (beta, root, condition) in enumerate(BETAS, start=1):
            cell, outline, total = sketch_cell(
                run_dir(root, condition, image_id), args.color, scratch)
            outline_counts.setdefault(beta, set()).add(outline)
            print(f"{image_id} beta={beta}: outline {outline}/{total}")
            paste_framed(canvas, cell, grid_x + col * (CELL + GAP), y)
    scratch.unlink(missing_ok=True)

    centered_text(draw, (grid_x, 0, grid_x + CELL, HEADER_H), "入力", font)
    for col, (beta, _, _) in enumerate(BETAS, start=1):
        counts = outline_counts[beta]
        assert len(counts) == 1, f"beta={beta} outline counts differ: {counts}"
        x = grid_x + col * (CELL + GAP)
        centered_text(draw, (x, 0, x + CELL, HEADER_H),
                      f"β = {beta}（外形 {counts.pop()}本）", font)

    if args.color:
        top = HEADER_H + grid_h
        x = grid_x
        for rgb, label in ((OUTLINE_RGB, "外形用ストローク"),
                           (ELEMENT_RGB, "要素用ストローク")):
            mid = top + LEGEND_H // 2
            draw.line([(x, mid), (x + 44, mid)], fill=rgb, width=6)
            draw.text((x + 56, mid), label, fill=(0, 0, 0), font=small,
                      anchor="lm")
            x += 56 + int(draw.textlength(label, font=small)) + 48
        draw.text((width - GAP, top + LEGEND_H // 2),
                  "色は初期化時の割り当て（D0b, n = 16, seed 0）",
                  fill=(90, 90, 90), font=small, anchor="rm")

    canvas.save(output)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
