"""Overview figure (c): the SAM 3 element masks of one run, as flat colour.

The masks are the ones the run used: the cached SAM 3 masks put through the
same steps as semantic_init (binarised, intersected with the foreground), on
the optimisation canvas, so the panel registers with the input, the initial
strokes and the final sketch. Nothing is recomputed: no segmenter, threshold or
duplicate rule runs here.

Drawing: white background, opaque masks with no antialiasing, painted from the
lightest weight up so the heavier element owns an overlapping pixel. An element
of weight >= 0.05 left with no visible pixel is then painted again on top,
lightest first. Then the outer boundary of every element of weight < 0.05
(one shared grey fill, so often hidden) in #888888, 1.5 px wide. Last, the
outer boundary of the foreground in #111111, 2 px wide, inside the mask. Written straight from the array with PIL.

Usage: python paper/scripts/make_sam3_mask_panel.py [--run RUN_DIR] [--output PNG]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_erosion, binary_fill_holes, distance_transform_edt, label,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import semantic_init  # noqa: E402

DEFAULT_RUN = (ROOT / "ControlSketch/output_v2_d0b/D0b_n32_s2/elephant/elephant_3/"
               "elephant_3_32_strokes_D0b_n32_s2")
DEFAULT_OUTPUT = ROOT / "paper/fig/assets/elephant_3_sam3_masks.png"
SEGMENTATION_KEY = "778e7eb705edeaf14fa9f85b"
LOW_WEIGHT = 0.05
LOW_COLOR = "#bbbbbb"
COLORS = {
    "trunk": "#e58fb5", "ears": "#f2c14e", "head": "#7fb069", "body": "#5b9bd5",
    "legs": "#9b7fd1", "tusks": "#e4572e", "eye": "#3fb8af",
}
OUTLINE_COLOR = "#111111"
OUTLINE_WIDTH = 2
# Elements below LOW_WEIGHT share one grey fill, so their own region is often
# hidden under a heavier one (belly under body). Their outer boundary, which is
# what enters the reference contour, is drawn on top instead.
LOW_EDGE_COLOR = "#888888"
LOW_EDGE_WIDTH = 1.5


def rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def color_for(name, weight):
    if weight < LOW_WEIGHT:
        return LOW_COLOR
    if name not in COLORS:
        raise SystemExit(f"no colour fixed for {name} (weight {weight:.3f})")
    return COLORS[name]


def load(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if meta["segmentation_key"] != SEGMENTATION_KEY:
        raise SystemExit(f"segmentation_key {meta['segmentation_key']} != {SEGMENTATION_KEY}")
    config = np.load(run_dir / "config.npy", allow_pickle=True).item()
    entry = next(parent / "_semantic_cache" / meta["cache_hash"]
                 for parent in run_dir.parents
                 if (parent / "_semantic_cache" / meta["cache_hash"]).is_dir())
    archive = np.load(entry / f"masks_{SEGMENTATION_KEY}.npz")
    cached = {str(name): archive[f"mask_{i:04d}"] for i, name in enumerate(archive["names"])}
    size = (config["render_size"], config["render_size"])
    foreground = semantic_init._mask_to_numpy(config["mask"], size) > 0
    parts = [p for p in meta["effective_parts"] if p["name"] != "outline" and p["has_mask"]]
    masks = {}
    for part in parts:
        binary = semantic_init._mask_to_numpy(cached[part["name"]], size) > 0
        masks[part["name"]] = binary & foreground  # as part_masks_for_loss
    return meta, config, foreground, parts, masks, entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(DEFAULT_RUN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    run_dir = Path(args.run).resolve()
    meta, config, foreground, parts, masks, entry = load(run_dir)
    size = foreground.shape

    # Lightest first; a stable sort keeps effective_parts order for ties.
    order = sorted(parts, key=lambda p: p["weight"])
    canvas = np.full((*size, 3), 255, dtype=np.uint8)
    owner = np.full(size, "", dtype=object)
    for part in order:
        mask = masks[part["name"]]
        canvas[mask] = rgb(color_for(part["name"], part["weight"]))
        owner[mask] = part["name"]

    # Outer boundary only: holes are filled first, the band lies inside the mask.
    filled = binary_fill_holes(foreground)
    band = filled & ~binary_erosion(filled, structure=np.ones((3, 3), bool),
                                    iterations=OUTLINE_WIDTH)

    # An element that weighs >= LOW_WEIGHT but ends up wholly hidden under
    # heavier region masks (eye inside head) is painted again on top, lightest
    # first. Its contour is in the reference, so the panel must show it.
    def visible(name):
        return int(((owner == name) & ~band).sum())

    before = {part["name"]: visible(part["name"]) for part in order}
    redrawn = [part for part in order
               if before[part["name"]] == 0 and part["weight"] >= LOW_WEIGHT]
    for part in redrawn:
        mask = masks[part["name"]]
        canvas[mask] = rgb(color_for(part["name"], part["weight"]))
        owner[mask] = part["name"]

    # Without antialiasing a 1.5 px line is the set of mask pixels whose centre
    # lies within 1.5 px of the outside, on the hole-filled mask.
    low = [part for part in order if part["weight"] < LOW_WEIGHT]
    edges = {}
    for part in low:
        region = binary_fill_holes(masks[part["name"]])
        inside = distance_transform_edt(region)
        edges[part["name"]] = region & (inside <= LOW_EDGE_WIDTH)
        canvas[edges[part["name"]]] = rgb(LOW_EDGE_COLOR)
        owner[edges[part["name"]]] = part["name"] + ":edge"

    canvas[band] = rgb(OUTLINE_COLOR)
    owner[band] = "outline"

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(output)

    print(f"{output}  {canvas.shape[1]}x{canvas.shape[0]} RGB")
    print(f"run {run_dir.name}  segmentation_key {meta['segmentation_key']}")
    print(f"{'element':8s} {'weight':>7s} {'order':>5s} {'pixels':>7s} {'visible':>7s}  colour")
    for rank, part in enumerate(order, 1):
        name = part["name"]
        print(f"{name:8s} {part['weight']:7.3f} {rank:5d} {int(masks[name].sum()):7d} "
              f"{int((owner == name).sum()):7d}  {color_for(name, part['weight'])}")
    print(f"{'outline':8s} {'':>7s} {'last':>5s} {int(band.sum()):7d} {int(band.sum()):7d}  "
          f"{OUTLINE_COLOR}")
    print("redrawn on top, in this order:", [p["name"] for p in redrawn] or "none")
    changed = [p for p in order if int((owner == p["name"]).sum()) != before[p["name"]]]
    print(f"{'element':8s} {'visible before':>14s} {'visible after':>13s}")
    for part in changed:
        name = part["name"]
        print(f"{name:8s} {before[name]:14d} {int((owner == name).sum()):13d}")
    print(f"boundary lines ({LOW_EDGE_COLOR}, {LOW_EDGE_WIDTH} px), weight < {LOW_WEIGHT}:")
    print(f"{'element':8s} {'line px':>8s} {'visible':>8s}")
    for part in low:
        name = part["name"]
        print(f"{name:8s} {int(edges[name].sum()):8d} {int((owner == name + ':edge').sum()):8d}")
    print(f"foreground {int(foreground.sum())} px, of which no element covers "
          f"{int((foreground & (owner == '')).sum())} px")
    report_legs(foreground, masks, entry, meta)
    return 0


def report_legs(foreground, masks, entry, meta):
    """Is a leg missing from the legs mask itself, or only from the drawing?"""
    union = np.zeros_like(foreground)
    for mask in masks.values():
        union |= mask
    uncovered, count = label(foreground & ~union, structure=np.ones((3, 3), bool))
    if count == 0:
        print("legs: every foreground pixel is under some mask")
        return
    sizes = np.bincount(uncovered.ravel())[1:]
    biggest = int(np.argmax(sizes)) + 1
    region = uncovered == biggest
    ys, xs = np.nonzero(region)
    print(f"largest foreground region under no mask: {int(region.sum())} px, "
          f"x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")
    print(f"  legs mask pixels inside it: {int((masks['legs'] & region).sum())}")
    legs, n_legs = label(masks["legs"], structure=np.ones((3, 3), bool))
    pieces = sorted((int((legs == i).sum()), i) for i in range(1, n_legs + 1))[::-1]
    for area, i in pieces:
        py, px = np.nonzero(legs == i)
        print(f"  legs component {area:6d} px  x {px.min()}-{px.max()}  y {py.min()}-{py.max()}")
    rows = json.loads((entry / f"segmentation_{SEGMENTATION_KEY}.json")
                      .read_text(encoding="utf-8"))["elements"]
    row = next(r for r in rows if r["element_id"] == "legs")
    print(f"  SAM 3 record: score {row['sam3_score']:.3f}, instances kept "
          f"{row['n_instances']}, instance area ratios {row['instance_area_ratios']}, "
          f"rejected {row['rejected']}")


if __name__ == "__main__":
    sys.exit(main())
