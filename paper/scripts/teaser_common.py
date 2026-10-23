"""Paths, F4 lookup, SVG rendering and the shared crop for the teaser figure.

Read only with respect to the experiment: every input is an existing run
directory or evaluation CSV, and nothing here writes outside paper/.

Conditions, all seed 0 and 2000 iterations, the same runs as fig:qualitative
and tab:quantitative (v2):
    kmeans  ControlSketch, v2 phase 4 (output_v2_kmeans, no geometry loss)
    d0b     the proposed method D0b, v2 seed-0 set: the images whose element
            set or weights change under the duplicate rule (phase 1,
            output_v2_d0b), the existing runs for the rest (output_stage1 for
            n=16, output_rerun_stage3_n / output_rerun_stage4_n32 for 24 / 32)
"""

import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "ControlSketch"
ANALYSIS = ROOT / "outputs/analysis"

STROKE_COUNTS = (32, 24, 16)
CONDITIONS = ("kmeans", "d0b")
CANVAS = 512

# Run layout: paths under RUNS, with {n}, {cls} and {image} filled in. These
# are the defaults; make_teaser.py replaces them with the `runs` section of
# paper/configs/teaser.yaml through configure().
RUN_PATTERNS = {
    "kmeans": "output_v2_kmeans/KM_n{n}_s0/{cls}/{image}/"
              "{image}_{n}_strokes_KM_n{n}_s0",
    # The images whose element set or weights the duplicate rule changes,
    # rerun in phase 1.
    "d0b_changed": "output_v2_d0b/D0b_n{n}_s0/{cls}/{image}/"
                   "{image}_{n}_strokes_D0b_n{n}_s0",
    # Seed-0 D0b runs whose element set and weights the rule leaves alone.
    "d0b_unchanged": {
        16: "output_stage1/D0b/{cls}/{image}/{image}_16_strokes_D0b",
        24: "output_rerun_stage3_n/D0b/{cls}/{image}/{image}_24_strokes_D0b",
        32: "output_rerun_stage4_n32/D0b/{cls}/{image}/"
            "{image}_32_strokes_D0b",
    },
}
CHANGED_IMAGES = ANALYSIS / "duplicate_rule/changed_images.txt"
# F4 files and the condition tag of the seed-0 rows in each.
F4_SOURCES = {
    ("d0b", 16): ("v2_d0b_s0_edge_prf.csv", "D0b_n16_s0"),
    ("d0b", 24): ("v2_d0b_s0_edge_prf.csv", "D0b_n24_s0"),
    ("d0b", 32): ("v2_d0b_s0_edge_prf.csv", "D0b_n32_s0"),
    ("kmeans", 16): ("v2_kmeans_p4_edge_prf.csv", "KM_n16_s0"),
    ("kmeans", 24): ("v2_kmeans_p4_edge_prf.csv", "KM_n24_s0"),
    ("kmeans", 32): ("v2_kmeans_p4_edge_prf.csv", "KM_n32_s0"),
}
F4_SIGMA = 4.0


def configure(runs):
    """Take run paths and F4 sources from a config's `runs` section."""
    global RUNS, CHANGED_IMAGES
    if not runs:
        return
    if "root" in runs:
        RUNS = ROOT / runs["root"]
    if "changed_images" in runs:
        CHANGED_IMAGES = ROOT / runs["changed_images"]
    for key in ("kmeans", "d0b_changed"):
        if key in runs:
            RUN_PATTERNS[key] = runs[key]
    if "d0b_unchanged" in runs:
        RUN_PATTERNS["d0b_unchanged"] = {
            int(n): pattern for n, pattern in runs["d0b_unchanged"].items()}
    for condition, by_n in (runs.get("f4") or {}).items():
        for n, (name, tag) in by_n.items():
            F4_SOURCES[(condition, int(n))] = (name, tag)


def changed_images():
    return {line.strip() for line in CHANGED_IMAGES.read_text().splitlines()
            if line.strip()}


def class_of(image_id):
    return image_id.rsplit("_", 1)[0]


def _d0b_pattern(image_id, n):
    if image_id in changed_images():
        return RUN_PATTERNS["d0b_changed"]
    return RUN_PATTERNS["d0b_unchanged"][n]


def _run(pattern, image_id, n):
    return RUNS / pattern.format(n=n, cls=class_of(image_id), image=image_id)


def d0b_run_root(image_id, n):
    """The output root holding this image's seed-0 D0b run (and its cache)."""
    return RUNS / Path(_d0b_pattern(image_id, n)).parts[0]


def d0b_run_dir(image_id, n):
    return _run(_d0b_pattern(image_id, n), image_id, n)


def kmeans_run_dir(image_id, n):
    return _run(RUN_PATTERNS["kmeans"], image_id, n)


def sketch_svg(condition, image_id, n):
    if condition == "kmeans":
        return kmeans_run_dir(image_id, n) / "final_svg.svg"
    return d0b_run_dir(image_id, n) / "final_svg.svg"


def input_png(image_id):
    """512^2 input in the original frame; identical across the D0b runs."""
    return d0b_run_dir(image_id, 16) / "input.png"


def image_ids():
    """Every image of the unchanged n=16 D0b output (all 50)."""
    base = RUNS / RUN_PATTERNS["d0b_unchanged"][16].split("/{cls}")[0]
    return sorted(p.name for p in base.glob("*/*") if p.is_dir())


def load_f4():
    """{(condition, n): {image_id: f4}} straight from the evaluation CSVs."""
    table = {}
    for key, (name, tag) in F4_SOURCES.items():
        with (ANALYSIS / name).open(newline="", encoding="utf-8") as stream:
            rows = [r for r in csv.DictReader(stream)
                    if r["condition"] == tag and float(r["sigma"]) == F4_SIGMA]
        values = {r["sample_id"]: float(r["f_score"]) for r in rows}
        if len(values) != len(rows):
            raise ValueError(f"duplicate rows for {key} in {name}")
        table[key] = values
    return table


def render_svg(path, scale=1.0):
    """Rasterise an SVG with cairosvg on a white background (RGB)."""
    import cairosvg
    png = cairosvg.svg2png(url=str(path), output_width=int(CANVAS * scale),
                           output_height=int(CANVAS * scale),
                           background_color="white")
    return Image.open(io.BytesIO(png)).convert("RGB")


def ink_bbox(image, threshold=128):
    """(x0, y0, x1, y1) of dark pixels, exclusive upper bound; None if blank."""
    dark = np.asarray(image.convert("L")) < threshold
    ys, xs = np.nonzero(dark)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def common_crop(image_id, margin=12):
    """One square crop shared by the input and all six sketches of an image.

    Union of the ink of all six sketches, padded by `margin` px, grown to a
    square about its centre and clamped to the canvas. mask.png is not used:
    it is saved in the optimisation frame, which is reframed for most images.
    """
    boxes = []
    for condition in CONDITIONS:
        for n in STROKE_COUNTS:
            boxes.append(ink_bbox(render_svg(sketch_svg(condition, image_id, n))))
    boxes = [b for b in boxes if b is not None]
    x0 = min(b[0] for b in boxes) - margin
    y0 = min(b[1] for b in boxes) - margin
    x1 = max(b[2] for b in boxes) + margin
    y1 = max(b[3] for b in boxes) + margin
    side = min(max(x1 - x0, y1 - y0), CANVAS)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - side / 2, 0), CANVAS - side)))
    top = int(round(min(max(cy - side / 2, 0), CANVAS - side)))
    return left, top, int(side), int(side)
