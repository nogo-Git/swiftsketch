"""Images for the "future work" slide of the interim presentation.

Post-processing only; no sketch is regenerated. Proposed method (D0b), seed 0,
the 50 evaluation images (outputs/analysis/v2_d0b_s0_eval_inputs).

1. Thin parts that are not drawn (guitar, bicycle; 5 images each)
   outputs/slides_future_work/linear_parts/<image>/
     input.png            evaluation input (original frame, 512 x 512)
     reference.png        the geometry-loss reference contour E the run optimized
                          against (edge_mask of reference_<key>.npz), mapped to the
                          original frame like the sketch; black 1-px lines on white
     reference_thick.png  the same pixels dilated to 3 px, for display only
     output_n{16,24,32}.png
     panel_n{16,24,32}.png  input | reference | output
   linear_parts/reference_parts.csv: per image and element, whether SAM kept
     it, whether it entered the reference and how many E pixels it owns
     (counted in the optimization frame, before the mapping to the original frame).
   contact_linear_parts.png: one row per image, input | reference | n16 | n24 | n32.

2. Lines that should be hidden (all 50 images, n = 16)
   outputs/slides_future_work/occlusion/<class>/<image>_{input,output_n16}.png
   contact_occlusion_n16.png: one row per class, (input, output) pairs.

Files that already exist are left untouched (reported as skipped).

Usage: python tools/make_slides_future_work.py
"""

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_review_c2c3_figure import to_original  # noqa: E402
from render_geo_reference import load_layers  # noqa: E402
from losses.geo_loss import _layer_edge, build_reference  # noqa: E402

INPUTS = ROOT / "outputs/analysis/v2_d0b_s0_eval_inputs"
OUT = ROOT / "outputs/slides_future_work"
NS = (16, 24, 32)
LINEAR_CLASSES = ("guitar", "bicycle")
SIZE = 512
GAP = 16
BORDER = (192, 192, 192)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sort_key(sample):
    name, index = sample.rsplit("_", 1)
    return name, int(index)


def save_new(image, path, written, skipped):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        skipped.append(path)
        return
    image.save(path)
    written.append(path)


def load_rgb(path):
    image = Image.open(path).convert("RGB")
    if image.size != (SIZE, SIZE):
        raise SystemExit(f"{path}: {image.size}, expected {SIZE} x {SIZE}")
    return image


def run_of(entry):
    return Path(entry["sketch_image"]).parent


def reference_original(run):
    """E of one run in the original frame, the reference key, and the run's config."""
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run / "config.npy", allow_pickle=True).item()
    cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
    edge = np.load(cache / f"reference_{meta['reference_key']}.npz")["edge_mask"].astype(bool)
    return to_original(edge, config), meta, config, edge


def part_owners(run, meta, config, edge):
    """Per element of the reference: E pixels it owns (as render_geo_reference.py)."""
    layers, _ = load_layers(run, meta, config)
    size = edge.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rebuilt = build_reference(sorted(((m, w) for _, m, w in layers), key=lambda t: t[1]),
                                  size=size, min_len=config["geo_min_component_len"],
                                  blur=config["geo_blur"], rho=config["geo_structure_rho"],
                                  device="cpu")
    if not np.array_equal(rebuilt["edge_mask"], edge):
        raise SystemExit(f"{run}: rebuilt reference differs from the cached one")
    owner = np.full(size, -1, dtype=np.int32)
    best = np.zeros(size, dtype=np.float32)
    for index, (_, mask, weight) in enumerate(layers):
        take = _layer_edge(mask, size) & (weight > best)
        owner[take] = index
        best[take] = weight
    owner[~edge] = -1
    return {name: int((owner == i).sum()) for i, (name, _, _) in enumerate(layers)}


def mask_image(mask):
    array = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    array[mask] = 0
    return Image.fromarray(array)


def framed(tile):
    tile = tile.copy()
    ImageDraw.Draw(tile).rectangle([0, 0, tile.width - 1, tile.height - 1], outline=BORDER)
    return tile


def row_panel(tiles):
    panel = Image.new("RGB", (len(tiles) * SIZE + (len(tiles) - 1) * GAP, SIZE), "white")
    for c, tile in enumerate(tiles):
        panel.paste(framed(tile), (c * (SIZE + GAP), 0))
    return panel


def contact_sheet(rows, labels, header, tile=256, label_w=150):
    font = ImageFont.truetype(FONT, 16)
    n_cols = max(len(r) for r in rows)
    head_h = 28
    sheet = Image.new("RGB", (label_w + n_cols * (tile + 6), head_h + len(rows) * (tile + 6)),
                      "white")
    draw = ImageDraw.Draw(sheet)
    for c, text in enumerate(header):
        draw.text((label_w + c * (tile + 6) + 4, 6), text, fill="black", font=font)
    for r, (cells, label) in enumerate(zip(rows, labels)):
        y = head_h + r * (tile + 6)
        draw.text((6, y + tile // 2 - 8), label, fill="black", font=font)
        for c, cell in enumerate(cells):
            sheet.paste(framed(cell.resize((tile, tile), Image.LANCZOS)),
                        (label_w + c * (tile + 6), y))
    return sheet


def linear_parts(entries, written, skipped):
    out = OUT / "linear_parts"
    samples = sorted((s for s, e in entries[16].items() if e["class_name"] in LINEAR_CLASSES),
                     key=sort_key)
    part_rows, sheet_rows = [], []
    for sample in samples:
        runs = {n: run_of(entries[n][sample]) for n in NS}
        refs = {n: reference_original(runs[n]) for n in NS}
        e_map = refs[16][0]
        if len({refs[n][1]["reference_key"] for n in NS}) != 1 \
                or any(not np.array_equal(e_map, refs[n][0]) for n in NS):
            raise SystemExit(f"{sample}: reference differs between n = 16, 24, 32")
        # The n = 16 run of guitar_0 predates effective_parts in meta.json; the
        # reference is the same, so the element breakdown comes from a run that has it.
        n_meta = next(n for n in NS if "effective_parts" in refs[n][1])
        _, meta, config, edge = refs[n_meta]
        owned = part_owners(runs[n_meta], meta, config, edge)
        offered = meta.get("candidates_offered", [])
        in_ref = {p["name"] for p in meta["effective_parts"] if p.get("in_reference")}
        for p in meta["effective_parts"]:
            part_rows.append({"image": sample, "element": p["name"], "kept_by_sam": 1,
                              "in_reference": int(p["name"] in in_ref),
                              "reference_px_opt_frame": owned.get(p["name"], 0),
                              "weight": round(p.get("weight", 1.0), 4)})
        for name in meta.get("sam_dropped_parts", []):
            part_rows.append({"image": sample, "element": name, "kept_by_sam": 0,
                              "in_reference": 0, "reference_px_opt_frame": 0, "weight": ""})
        print(f"{sample}: E {int(edge.sum())} px (optimization frame); " + ", ".join(
            f"{k} {v}" for k, v in owned.items()) + f"; dropped {meta.get('sam_dropped_parts')}"
            f"; offered {offered}", flush=True)

        entry = entries[16][sample]
        tiles = {"input": load_rgb(entry["reference_image"]),
                 "reference": mask_image(e_map),
                 "reference_thick": mask_image(binary_dilation(e_map, np.ones((3, 3), bool)))}
        for n in NS:
            if Path(entries[n][sample]["reference_image"]).read_bytes() != \
                    Path(entry["reference_image"]).read_bytes():
                raise SystemExit(f"{sample}: input differs between n = 16 and n = {n}")
            tiles[f"output_n{n}"] = load_rgb(entries[n][sample]["sketch_image"])
        for name, image in tiles.items():
            save_new(image, out / sample / f"{name}.png", written, skipped)
        for n in NS:
            save_new(row_panel([tiles["input"], tiles["reference"], tiles[f"output_n{n}"]]),
                     out / sample / f"panel_n{n}.png", written, skipped)
        sheet_rows.append([tiles["input"], tiles["reference_thick"]]
                          + [tiles[f"output_n{n}"] for n in NS])

    csv_path = out / "reference_parts.csv"
    if csv_path.exists():
        skipped.append(csv_path)
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(part_rows[0]))
            writer.writeheader()
            writer.writerows(part_rows)
        written.append(csv_path)
    save_new(contact_sheet(sheet_rows, samples,
                           ["input", "reference (3 px)", "n = 16", "n = 24", "n = 32"]),
             OUT / "contact_linear_parts.png", written, skipped)


def occlusion(entries, written, skipped):
    by_class = {}
    for sample, entry in entries[16].items():
        by_class.setdefault(entry["class_name"], []).append(sample)
    rows, labels = [], []
    for cls in sorted(by_class):
        row = []
        for sample in sorted(by_class[cls], key=sort_key):
            entry = entries[16][sample]
            pair = (load_rgb(entry["reference_image"]), load_rgb(entry["sketch_image"]))
            save_new(pair[0], OUT / "occlusion" / cls / f"{sample}_input.png", written, skipped)
            save_new(pair[1], OUT / "occlusion" / cls / f"{sample}_output_n16.png",
                     written, skipped)
            row += pair
        rows.append(row)
        labels.append(cls)
    header = []
    for k in range(max(len(r) for r in rows) // 2):
        header += [f"input {k + 1}", f"n = 16 {k + 1}"]
    save_new(contact_sheet(rows, labels, header, tile=240, label_w=90),
             OUT / "contact_occlusion_n16.png", written, skipped)
    # Per class, the image names in reading order of the sheet.
    order = OUT / "occlusion" / "order.txt"
    if order.exists():
        skipped.append(order)
    else:
        order.write_text("".join(f"{cls}: {' '.join(sorted(by_class[cls], key=sort_key))}\n"
                                 for cls in sorted(by_class)), encoding="utf-8")
        written.append(order)


def main():
    entries = {n: {r["sample_id"]: r for r in rows_of(INPUTS / f"D0b_n{n}_s0.csv")} for n in NS}
    if any(len(v) != 50 or sorted(v) != sorted(entries[16]) for v in entries.values()):
        raise SystemExit("the n = 16, 24, 32 sets do not share the same 50 images")
    written, skipped = [], []
    linear_parts(entries, written, skipped)
    occlusion(entries, written, skipped)
    print(f"wrote {len(written)} files under {OUT}; skipped {len(skipped)} existing")
    for path in skipped:
        print(f"  skipped {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
