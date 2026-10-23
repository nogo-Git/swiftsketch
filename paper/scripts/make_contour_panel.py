"""Overview figure (d): the contours after the outline overlap is removed, and
the initial points, in the colours of panel (c).

The segments and points are what the run used: semantic_init's own
build_semantic_initial_points is called with the run's masks, weights and
settings (nothing re-implemented), and the result is checked against the run's
records (the stroke assignment in semantic_stroke_analysis.csv and the first
control points in svg_logs/svg_iter0.svg, which is saved after one Adam step,
so within lr = 0.8 px).

Lines only on white: weight < 0.05 elements in #888888 at 1.5 px, the others in
their panel (c) colour at 3 px with round ends (lightest weight first), the
outline closed curve in #111111 at 2 px, then every initial point as a #111111
disc of radius 4 px with a 1 px white rim. Drawn at 4x and box-filtered down to
512x512 so the fractional widths are exact; the canvas is the optimisation
canvas, as in panel (c).

Usage: python paper/scripts/make_contour_panel.py [--run RUN_DIR] [--output PNG]
"""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sam3_mask_panel as panel_c  # noqa: E402  (same masks, colours, run)
import semantic_init  # noqa: E402  (on the path through panel_c)

DEFAULT_OUTPUT = panel_c.ROOT / "paper/fig/assets/elephant_3_contours_points.png"
SCALE = 4
OUTLINE = ("#111111", 2.0)
ELEMENT_WIDTH = 3.0
LOW = (panel_c.LOW_EDGE_COLOR, panel_c.LOW_EDGE_WIDTH)
POINT_RADIUS = 4.0
POINT_RIM = 1.0
ADAM_STEP = 0.8


def initialise(run_dir):
    """build_semantic_initial_points exactly as painter_params calls it."""
    meta, config, _, parts, masks, _ = panel_c.load(run_dir)
    names = [p["name"] for p in parts]
    weights = {p["name"]: p["weight"] for p in parts}
    # effective_parts holds the floats parsed from the run's weights_text, which
    # from_components wrote with :.8f, so this reproduces that text exactly.
    parts_text = ",".join(["outline"] + names)
    weights_text = ",".join(["outline=1.0"] + [f"{n}={weights[n]:.8f}" for n in names])
    cached = {n: masks[n] for n in names}
    result = semantic_init.build_semantic_initial_points(
        mask=config["mask"],
        total_points=config["num_strokes"],
        canvas_width=config["render_size"],
        canvas_height=config["render_size"],
        parts_text=parts_text,
        weights_text=weights_text,
        part_masks=cached,
        min_perimeter=config["semantic_min_perimeter"],
        outline_overlap_tolerance=config["semantic_outline_overlap_tolerance"],
        curvature_sampling=config["semantic_curvature_sampling"] == 1,
        curvature_weight=config["semantic_curvature_weight"],
        curvature_window=config["semantic_curvature_window"],
        min_sampling_density=config["semantic_min_sampling_density"],
        return_metadata=True,
        return_analysis_contours=True,
        outline_budget_ratio=float(config["outline_budget_ratio"]),
        instance_floor=config["instance_floor"],
        instance_counts=None,
        instance_placement=config["instance_placement"],
        weight_threshold=float(config["weight_threshold"]),
    )
    points, _, stroke_parts, _, contours = result
    return meta, config, parts, np.asarray(points), list(stroke_parts), contours


def check_against_run(run_dir, points, stroke_parts):
    recorded = [row["assigned_part_name"] for row in csv.DictReader(
        (run_dir / "semantic_stroke_analysis.csv").open(encoding="utf-8"))
        if row["step"] == "0"]
    if recorded != stroke_parts:
        raise SystemExit("stroke assignment differs from semantic_stroke_analysis.csv")
    svg = (run_dir / "svg_logs/svg_iter0.svg").read_text(encoding="utf-8")
    first = np.array([[float(x), float(y)] for x, y in
                      re.findall(r'd="M ([\d.e+-]+) ([\d.e+-]+)', svg)])
    gap = np.abs(first - points).max()
    if first.shape != points.shape or gap > ADAM_STEP + 1e-3:
        raise SystemExit(f"initial points differ from svg_iter0 by {gap:.3f} px")
    return gap


def draw_polyline(draw, points, closed, color, width):
    pts = [(float(x) * SCALE + SCALE / 2, float(y) * SCALE + SCALE / 2) for x, y in points]
    if closed:
        pts.append(pts[0])
    w = max(int(round(width * SCALE)), 1)
    if len(pts) > 1:
        draw.line(pts, fill=color, width=w, joint="curve")
    r = w / 2
    for x, y in ([pts[0], pts[-1]] if not closed else []):  # round ends
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(panel_c.DEFAULT_RUN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    run_dir = Path(args.run).resolve()
    meta, config, parts, points, stroke_parts, contours = initialise(run_dir)
    gap = check_against_run(run_dir, points, stroke_parts)

    size = config["render_size"]
    image = Image.new("RGB", (size * SCALE, size * SCALE), "white")
    draw = ImageDraw.Draw(image)
    weight = {p["name"]: p["weight"] for p in parts}
    low = sorted((n for n in contours if n != "outline" and weight[n] < panel_c.LOW_WEIGHT),
                 key=lambda n: weight[n])
    high = sorted((n for n in contours if n != "outline" and weight[n] >= panel_c.LOW_WEIGHT),
                  key=lambda n: weight[n])
    style = {n: LOW for n in low}
    style.update({n: (panel_c.color_for(n, weight[n]), ELEMENT_WIDTH) for n in high})
    style["outline"] = OUTLINE
    for name in low + high + ["outline"]:
        color, width = style[name]
        for segment in contours.get(name, []):
            draw_polyline(draw, segment["points"], segment["closed"], color, width)
    outer, inner = (POINT_RADIUS + POINT_RIM) * SCALE, POINT_RADIUS * SCALE
    for x, y in points:
        cx, cy = x * SCALE + SCALE / 2, y * SCALE + SCALE / 2
        draw.ellipse([cx - outer, cy - outer, cx + outer, cy + outer], fill="white")
        draw.ellipse([cx - inner, cy - inner, cx + inner, cy + inner], fill="#111111")
    image = image.resize((size, size), Image.Resampling.BOX)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)

    counts = Counter(stroke_parts)
    expected = {p["name"]: p["n_strokes"] for p in meta["effective_parts"]}
    print(f"{output}  {size}x{size} RGB")
    print(f"matches the run: stroke assignment identical, P0 within {gap:.3f} px of svg_iter0")
    print(f"{'element':8s} {'weight':>7s} {'segments':>8s} {'length px':>9s} "
          f"{'points':>6s} {'meta':>4s}  colour, width")
    mismatch = []
    for name in ["outline"] + sorted(weight, key=lambda n: -weight[n]):
        segments = contours.get(name, [])
        length = sum(semantic_init._polyline_length(np.asarray(s["points"]), s["closed"])
                     for s in segments)
        color, width = style.get(name, ("(no segment)", 0))
        w = 1.0 if name == "outline" else weight[name]
        print(f"{name:8s} {w:7.3f} {len(segments):8d} {length:9.1f} "
              f"{counts.get(name, 0):6d} {expected.get(name, 0):4d}  {color}, {width:g} px")
        if counts.get(name, 0) != expected.get(name, 0):
            mismatch.append(name)
    print("initial point counts match meta.json n_strokes" if not mismatch
          else f"MISMATCH with meta.json n_strokes: {mismatch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
