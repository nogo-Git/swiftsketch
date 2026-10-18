"""Result-image candidates for the interim presentation slides.

Post-processing only; no sketch is regenerated. Evaluation results of the 50
images, seeds 0-2, n = 16/24/32: proposed method (D0b) and ControlSketch (KM,
the ControlSketch column of the paper figures).

Writes under outputs/slides_candidates/:

  ink_per_image.csv   every image and seed: drawn pixels (final_sketch.png < 128)
                      of the proposed method and ControlSketch at n = 32/24/16,
                      and the drop n = 32 -> 16 of the proposed method
  candidates.csv      the chosen candidates with the reason (picked by eye)
  contact_simplicity.png       1. input | proposed n = 32 | 24 | 16
  contact_vs_controlsketch.png 2. input | ControlSketch 32 | 24 | 16 | proposed 32 | 24 | 16
  simplicity/<image>_s<seed>/{input,proposed_n32,proposed_n24,proposed_n16}.png
  vs_controlsketch/<image>_s<seed>/{input,controlsketch_n{32,24,16},proposed_n{32,24,16}}.png

Each row is cut from one rectangle: the bounding box of the foreground of every
image in the row (non-white pixels of the 512 x 512 input and sketches) with a
24 px margin at the output scale; the longer side is 1024 px. Sketches are
re-rendered from final_svg.svg with the rectangle as the viewBox (strokes
outside the 512 canvas blanked, as in final_sketch.png); the input, which
exists only at 512 x 512, is upscaled with Lanczos. Existing files are never
overwritten.

Usage: python tools/make_slides_candidates.py
"""

import csv
import io
import re
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
OUT = ROOT / "outputs/slides_candidates"
NS = (32, 24, 16)
SEEDS = (0, 1, 2)
SIZE = 512
LONG_SIDE = 1024
MARGIN = 24
INK = 250
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# 1. Fewer strokes, simpler drawing (proposed method), in recommended order.
SIMPLICITY = (
    ("guitar_3", 0, "n=32 の弦の束とサウンドホールの細かい線が n=24 で円 1 つに、n=16 で小さな楕円だけになり、"
                    "ボディ・ネック・ヘッドの輪郭は 3 本数とも保たれる（線の画素数 -31%）"),
    ("airplane_0", 1, "n=32 の車輪・脚の細部が n=16 では短い線数本に減り、胴体・主翼・エンジンは残る"),
    ("flower_1", 1, "n=32 の中心の渦と下側の花びらの線が n=16 では中心の輪 1 つと花びら数枚に減り、"
                    "花全体の輪郭と茎は残る"),
    ("rabbit_1", 0, "n=32 の目・口・足先の線が n=16 では目と輪郭だけに整理され、3 本数ともきれい"),
    ("horse_9", 1, "n=32 のたてがみ・ひづめ・脚の内側の線が n=16 で省かれ、頭・胴・脚 4 本の輪郭は残る"),
    ("fish_12", 2, "n=32 のひれの縁の細かい線が n=16 で少なくなり、体・尾びれ・背びれの形は残る"),
    ("elephant_3", 1, "n=32 の脚の内側・耳の縁の線が n=16 で省かれる（n=16 は頭の付近で線が少し交差する）"),
)

# 2. Parts lost by ControlSketch but kept by the proposed method, n = 16, same seed.
VS_CONTROLSKETCH = (
    ("airplane_0", 2, "ControlSketch の n=16 では胴体が小さな円に崩れて消えているが、"
                      "提案手法では細長い胴体と両翼・エンジンが残っている"),
    ("flower_1", 0, "ControlSketch の n=16 では花全体の輪郭と茎が消えて花びらの断片だけだが、"
                    "提案手法では花の輪郭・中心・茎が残っている"),
    ("horse_8", 1, "ControlSketch の n=16 では頭が首の線だけになり鼻先・顔が欠けているが、"
                   "提案手法では頭の形と 4 本の脚が残っている"),
    ("guitar_7", 0, "ControlSketch の n=16 ではネックとヘッドが途切れた短い線になっているが、"
                    "提案手法ではネックの平行な 2 本の線が残っている"),
    ("rabbit_1", 0, "ControlSketch の n=16 では片耳の輪郭と胸から前足にかけての線が欠けているが、"
                    "提案手法では両耳と胴体の輪郭が閉じている"),
    ("flower_5", 0, "ControlSketch の n=16 では花びらがばらばらの放射状の線になり形が崩れているが、"
                    "提案手法では花びらの輪郭と中心の円が残っている"),
    ("airplane_3", 0, "ControlSketch の n=16 では機首・胴体が上に浮いた輪と線に崩れているが、"
                      "提案手法では胴体の輪郭と垂直尾翼が残っている"),
    ("fish_12", 1, "ControlSketch の n=16 では尾びれが描かれていないが、提案手法では尾びれと背びれが残っている"),
)


def eval_csv(cond, n, seed):
    if cond == "CS":
        return ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s{seed}.csv"
    folder = "v2_d0b_s0_eval_inputs" if seed == 0 else "v2_d0b_p3_eval_inputs"
    return ANALYSIS / folder / f"D0b_n{n}_s{seed}.csv"


def load_entries():
    entries = {}
    for cond in ("P", "CS"):
        for n in NS:
            for seed in SEEDS:
                with eval_csv(cond, n, seed).open(newline="", encoding="utf-8") as stream:
                    rows = {r["sample_id"]: r for r in csv.DictReader(stream)}
                if len(rows) != 50:
                    raise SystemExit(f"{eval_csv(cond, n, seed)}: {len(rows)} images")
                entries[(cond, n, seed)] = rows
    samples = sorted(entries[("P", 16, 0)])
    if any(sorted(v) != samples for v in entries.values()):
        raise SystemExit("the runs do not share the same 50 images")
    return entries, samples


def ink_pixels(path):
    return int((np.asarray(Image.open(path).convert("L")) < 128).sum())


def render_svg(run, box, size):
    """final_svg.svg over box = (x0, y0, w, h) in 512-px units, at size = (W, H)."""
    svg = (run / "final_svg.svg").read_text(encoding="utf-8")
    x0, y0, w, h = box
    head = re.search(r"<svg\b[^>]*>", svg)
    tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", head.group(0))
    tag = tag[:-1] + f' width="{size[0]}" height="{size[1]}" viewBox="{x0} {y0} {w} {h}">'
    svg = svg[:head.start()] + tag + svg[head.end():]
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size[0],
                           output_height=size[1], background_color="white")
    array = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).copy()
    kx, ky = size[0] / w, size[1] / h
    inside = np.zeros((size[1], size[0]), dtype=bool)
    left, top = int(round(-x0 * kx)), int(round(-y0 * ky))
    right, bottom = int(round((SIZE - x0) * kx)), int(round((SIZE - y0) * ky))
    inside[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)] = True
    array[~inside] = 255
    return Image.fromarray(array)


def crop_raster(image, box, size):
    x0, y0, w, h = box
    pad = int(np.ceil(max(w, h)))
    canvas = Image.new("RGB", (image.width + 2 * pad, image.height + 2 * pad), "white")
    canvas.paste(image, (pad, pad))
    return canvas.resize(size, Image.LANCZOS,
                         box=(x0 + pad, y0 + pad, x0 + pad + w, y0 + pad + h))


def row_box(images):
    """Shared rectangle (512-px units) and output size for one row."""
    ink = np.zeros((SIZE, SIZE), dtype=bool)
    for image in images:
        ink |= np.asarray(image.convert("L")) < INK
    ys, xs = np.nonzero(ink)
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = (LONG_SIDE - 2 * MARGIN) / max(right - left, bottom - top)
    out_w = int(round((right - left) * k)) + 2 * MARGIN
    out_h = int(round((bottom - top) * k)) + 2 * MARGIN
    box = (left - MARGIN / k, top - MARGIN / k, out_w / k, out_h / k)
    return box, (out_w, out_h)


def save_new(image, path, written):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    image.save(path)
    written.append(path)


def make_row(entries, sample, seed, columns, folder, written):
    """columns: (file stem, cond, n); cond None is the input."""
    def source(cond, n):
        if cond is None:
            return entries[("P", 16, 0)][sample]["reference_image"]
        return entries[(cond, n, seed)][sample]["sketch_image"]

    full = [Image.open(source(c, n)).convert("RGB") for _, c, n in columns]
    box, size = row_box(full)
    tiles = []
    for (stem, cond, n), image in zip(columns, full):
        if cond is None:
            tile = crop_raster(image, box, size)
        else:
            tile = render_svg(Path(source(cond, n)).parent, box, size)
        save_new(tile, OUT / folder / f"{sample}_s{seed}" / f"{stem}.png", written)
        tiles.append(tile)
    return tiles


def contact_sheet(rows, header, height=260, label_w=170, gap=10):
    font = ImageFont.truetype(FONT, 16)
    widths = [[int(round(t.width * height / t.height)) for t in tiles] for _, tiles in rows]
    n_cols = len(header)
    col_w = [max(w[c] for w in widths) for c in range(n_cols)]
    head_h = 30
    sheet = Image.new("RGB", (label_w + sum(col_w) + gap * n_cols,
                              head_h + len(rows) * (height + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    x = label_w
    for c, text in enumerate(header):
        draw.text((x + 4, 6), text, fill="black", font=font)
        x += col_w[c] + gap
    for r, (label, tiles) in enumerate(rows):
        y = head_h + r * (height + gap)
        draw.text((6, y + height // 2 - 20), label, fill="black", font=font)
        x = label_w
        for c, tile in enumerate(tiles):
            thumb = tile.resize((widths[r][c], height), Image.LANCZOS)
            sheet.paste(thumb, (x + (col_w[c] - thumb.width) // 2, y))
            draw.rectangle([x + (col_w[c] - thumb.width) // 2 - 1, y - 1,
                            x + (col_w[c] + thumb.width) // 2, y + height],
                           outline=(200, 200, 200))
            x += col_w[c] + gap
    return sheet


def write_csv(path, rows, written):
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    written.append(path)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    entries, samples = load_entries()
    OUT.mkdir(parents=True)
    written = []

    ink_rows = []
    for sample in samples:
        for seed in SEEDS:
            row = {"image": sample, "class": entries[("P", 16, 0)][sample]["class_name"],
                   "seed": seed}
            for cond, label in (("P", "proposed"), ("CS", "controlsketch")):
                for n in NS:
                    row[f"{label}_n{n}_px"] = ink_pixels(entries[(cond, n, seed)][sample]
                                                         ["sketch_image"])
            row["proposed_drop_32_to_16_px"] = row["proposed_n32_px"] - row["proposed_n16_px"]
            row["proposed_ratio_16_over_32"] = round(row["proposed_n16_px"]
                                                     / row["proposed_n32_px"], 4)
            ink_rows.append(row)
    write_csv(OUT / "ink_per_image.csv", ink_rows, written)
    ink = {(r["image"], r["seed"]): r for r in ink_rows}

    cand_rows, sheet1, sheet2 = [], [], []
    columns1 = [("input", None, None)] + [(f"proposed_n{n}", "P", n) for n in NS]
    for rank, (sample, seed, reason) in enumerate(SIMPLICITY, 1):
        tiles = make_row(entries, sample, seed, columns1, "simplicity", written)
        r = ink[(sample, seed)]
        sheet1.append((f"{sample}\nseed {seed}", tiles))
        cand_rows.append({"slide": "1_simplicity", "rank": rank, "image": sample, "seed": seed,
                          "proposed_n32_px": r["proposed_n32_px"],
                          "proposed_n16_px": r["proposed_n16_px"],
                          "ratio_16_over_32": r["proposed_ratio_16_over_32"], "reason": reason})
    columns2 = [("input", None, None)] + [(f"controlsketch_n{n}", "CS", n) for n in NS] \
        + [(f"proposed_n{n}", "P", n) for n in NS]
    for rank, (sample, seed, reason) in enumerate(VS_CONTROLSKETCH, 1):
        tiles = make_row(entries, sample, seed, columns2, "vs_controlsketch", written)
        r = ink[(sample, seed)]
        sheet2.append((f"{sample}\nseed {seed}", tiles))
        cand_rows.append({"slide": "2_vs_controlsketch", "rank": rank, "image": sample,
                          "seed": seed, "proposed_n32_px": r["proposed_n32_px"],
                          "proposed_n16_px": r["proposed_n16_px"],
                          "ratio_16_over_32": r["proposed_ratio_16_over_32"], "reason": reason})
    write_csv(OUT / "candidates.csv", cand_rows, written)
    save_new(contact_sheet(sheet1, ["input", "proposed n=32", "n=24", "n=16"]),
             OUT / "contact_simplicity.png", written)
    save_new(contact_sheet(sheet2, ["input", "ControlSketch n=32", "n=24", "n=16",
                                    "proposed n=32", "n=24", "n=16"], height=200),
             OUT / "contact_vs_controlsketch.png", written)
    print(f"wrote {len(written)} files under {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
