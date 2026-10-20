"""Review sheets for the summary slide of the interim presentation, outputs/slides_mid2/summary_review/.

ControlSketch (KM_n16_s<seed>) and the proposed method (D0b, n = 16) for all
50 evaluated images and seeds 0, 1, 2, i.e. the runs of the three-seed table
(the sketches scored by the evaluator, found through
tools/summarize_three_seeds.load). Existing outputs only, no GPU.

    sheet_<class>.png    one row per image x seed: "<image> seed<k>" | input |
                         ControlSketch | proposed, 300 px square cells showing
                         the whole 512 canvas; 5 images x 3 seeds = 15 rows
    sheet_unlisted.png   the same for the images not yet candidates (UNLISTED_EXCLUDE)
    c_<image>_s<k>.png   input | ControlSketch | proposed, no text: the style of
                         c_<image>.png in outputs/slides_mid2/ (one shared
                         rectangle, short side >= 1024 px, frame on the input)
    scores.csv           F4 (sigma 4), Recognition, DreamSim, MS-SSIM of both
                         methods from the existing evaluation, and the F4
                         difference (proposed - ControlSketch)

Strokes are drawn from final_svg.svg with the stroke width of the SVG (5.0 in
512 units). Resume: every file that exists is skipped; files are written to a
temporary name and renamed. Files outside summary_review/ are only read.

Usage: python tools/make_slides_summary_review.py
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import summarize_three_seeds as three  # noqa: E402
from make_slides_mid2 import (ROOT, SIZE, crop_raster, ink_mask, render, save,  # noqa: E402
                              shared_box, strip, svg_paths, write_csv)

OUT = ROOT / "outputs/slides_mid2/summary_review"
N = 16
SEEDS = (0, 1, 2)
METHODS = (("CS", "ControlSketch"), ("D0b", "proposed"))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CELL = 300
GAP = 8
GROUP_GAP = 20
LABEL_W = 150
HEADER_H = 32
CELL_BORDER = (200, 200, 200)
COLUMNS = ("入力画像", "ControlSketch", "提案手法")

# Already slide candidates (given), and the teapot / airplane images of the
# existing figures:
#   paper/configs/qualitative_v3.yaml          teapot_0, airplane_0
#   tools/make_init_only_figure_v4.py          teapot_2, airplane_7
#   tools/make_slides_figures*.py,
#   tools/make_slides_qual_no24.py             airplane_3, airplane_0
#   tools/make_slides_mid2.py (A, B)           airplane_0, airplane_3, airplane_4, airplane_7
UNLISTED_EXCLUDE = (
    "horse_8", "airplane_0", "airplane_4", "rabbit_1", "rabbit_4", "flower_1", "flower_5",
    "guitar_7", "fish_10", "house_21", "elephant_3",
    "teapot_0", "teapot_2", "airplane_3", "airplane_7",
)


def image_key(image):
    name, number = image.rsplit("_", 1)
    return name, int(number)


def load_all():
    """{(image, seed): {method: {metric..., "run": run dir}}}."""
    table = {}
    for method, _ in METHODS:
        for seed in SEEDS:
            for image, values in three.load(method, N, seed).items():
                run = Path(values["sketch"]).parent.resolve()
                if not (run / "final_svg.svg").exists():
                    raise SystemExit(f"missing {run / 'final_svg.svg'}")
                table.setdefault((image, seed), {})[method] = {**values, "run": run}
    return table


def full_tiles(entry):
    """input, ControlSketch, proposed over the whole 512 canvas, CELL px square."""
    run = entry["D0b"]["run"]
    source = Image.open(run / "input.png").convert("RGB")
    tiles = [source.resize((CELL, CELL), Image.LANCZOS)]
    tiles += [render((0, 0, SIZE, SIZE), (CELL, CELL), svg_paths(entry[m]["run"] / "final_svg.svg"))
              for m, _ in METHODS]
    return tiles


def make_triple(entry, path):
    if path.exists():
        return
    runs = [entry[m]["run"] for m, _ in METHODS]
    source = Image.open(runs[-1] / "input.png").convert("RGB")
    sketches = [Image.open(run / "final_sketch.png").convert("RGB") for run in runs]
    box, size = shared_box([ink_mask(source)] + [ink_mask(s) for s in sketches])
    tiles = [crop_raster(source, box, size)]
    tiles += [render(box, size, svg_paths(run / "final_svg.svg")) for run in runs]
    save(strip(tiles, framed=(0,)), path)


def make_sheet(table, keys, path):
    """One row per (image, seed): label | input | ControlSketch | proposed."""
    if path.exists():
        return
    font = ImageFont.truetype(FONT, 16)
    width = LABEL_W + 3 * CELL + 3 * GAP + GAP
    groups = len({image for image, _ in keys})
    height = HEADER_H + len(keys) * (CELL + GAP) + (groups - 1) * GROUP_GAP + GAP
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    for c, name in enumerate(COLUMNS):
        x = LABEL_W + GAP + c * (CELL + GAP)
        draw.text((x + CELL // 2, HEADER_H // 2), name, fill="black", font=font, anchor="mm")
    y = HEADER_H
    previous = None
    for image, seed in keys:
        if previous is not None and image != previous:
            y += GROUP_GAP
        previous = image
        draw.text((GAP, y + CELL // 2), f"{image} seed{seed}", fill="black", font=font, anchor="lm")
        for c, tile in enumerate(full_tiles(table[(image, seed)])):
            x = LABEL_W + GAP + c * (CELL + GAP)
            sheet.paste(tile, (x, y))
            draw.rectangle([x - 1, y - 1, x + CELL, y + CELL], outline=CELL_BORDER)
        y += CELL + GAP
    save(sheet, path)


def scores(table):
    rows = []
    for image, seed in sorted(table, key=lambda k: (image_key(k[0]), k[1])):
        entry = table[(image, seed)]
        row = {"image": image, "seed": seed}
        for metric, column in (("F4", "F4"), ("Recognition", "Recognition"),
                               ("DreamSIM", "DreamSim"), ("MS-SSIM", "MS-SSIM")):
            for method, label in METHODS:
                row[f"{column}_{label}"] = round(entry[method][metric], 4)
        row["F4_diff"] = round(entry["D0b"]["F4"] - entry["CS"]["F4"], 4)
        for method, label in METHODS:
            row[f"run_{label}"] = str(entry[method]["run"].relative_to(ROOT))
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = load_all()
    images = sorted({image for image, _ in table}, key=image_key)
    if len(images) != 50 or len(table) != 50 * len(SEEDS):
        raise SystemExit(f"expected 50 images x {len(SEEDS)} seeds, got {len(table)}")
    unknown = set(UNLISTED_EXCLUDE) - set(images)
    if unknown:
        raise SystemExit(f"excluded images not in the evaluation set: {sorted(unknown)}")

    for image in images:
        for seed in SEEDS:
            make_triple(table[(image, seed)], OUT / f"c_{image}_s{seed}.png")
        print(f"c_{image}_s*.png", flush=True)

    for cls in sorted({image_key(i)[0] for i in images}):
        keys = [(i, s) for i in images if image_key(i)[0] == cls for s in SEEDS]
        make_sheet(table, keys, OUT / f"sheet_{cls}.png")
        print(f"sheet_{cls}.png", flush=True)
    unlisted = [i for i in images if i not in UNLISTED_EXCLUDE]
    make_sheet(table, [(i, s) for i in unlisted for s in SEEDS], OUT / "sheet_unlisted.png")
    print(f"sheet_unlisted.png: {len(unlisted)} images: {' '.join(unlisted)}")

    path = OUT / "scores.csv"
    if not path.exists():
        write_csv(path, scores(table))
    print("scores.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
