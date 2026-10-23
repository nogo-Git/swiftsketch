"""Draw the SAM3 element masks one run used, from its semantic cache.

No segmenter is run: the masks are the cached ones (already intersected with
the foreground and merged over instances), on the image SAM3 received (the run's
input_image from config.npy, i.e. the optimisation frame). Each panel names how
the run treated the element: used (with its weight), removed by the duplicate
rule (and for which element), or not detected.

Usage: python tools/render_element_masks.py RUN_DIR [--output PNG]
(default output: outputs/analysis/element_masks/<run name>.png)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
    (152, 223, 138), (255, 152, 150),
]


def find_cache_entry(run_dir, cache_hash):
    for parent in [run_dir, *run_dir.parents]:
        entry = parent / "_semantic_cache" / cache_hash
        if entry.is_dir():
            return entry
    raise SystemExit(f"no _semantic_cache/{cache_hash} above {run_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--output")
    parser.add_argument(
        "--combined-only", action="store_true",
        help="write only the overlay of every element the run used, with a "
             "legend naming the colours",
    )
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run_dir / "config.npy", allow_pickle=True).item()
    entry = find_cache_entry(run_dir, meta["cache_hash"])
    archive = np.load(entry / f"masks_{meta['segmentation_key']}.npz")
    masks = {str(name): archive[f"mask_{i:04d}"] > 0
             for i, name in enumerate(archive["names"])}
    rows = json.loads((entry / f"segmentation_{meta['segmentation_key']}.json")
                      .read_text(encoding="utf-8"))["elements"]
    used = {p["name"]: p for p in meta.get("effective_parts", []) if p["name"] != "outline"}
    removed = {d["removed"]: d for d in meta.get("duplicates_removed", [])}

    image = np.asarray(config["input_image"].convert("RGB"), dtype=np.float32)
    size = image.shape[:2]
    if any(mask.shape != size for mask in masks.values()):
        raise SystemExit("mask size differs from the input image")
    foreground = np.asarray(config["mask"].cpu().numpy() if hasattr(config["mask"], "cpu")
                            else config["mask"]) > 0.5

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from scipy.ndimage import binary_erosion

    jp = FontProperties(fname=CJK_FONT, size=8.5)
    jp_head = FontProperties(fname=CJK_FONT, size=10)

    def overlay(mask, color, alpha=0.55):
        out = image * 0.45 + 255 * 0.55  # faded image, so the mask reads
        out[mask] = out[mask] * (1 - alpha) + np.array(color) * alpha
        edge = mask & ~binary_erosion(mask, iterations=1)
        out[edge] = color
        return out.astype(np.uint8)

    # Crop every panel to the foreground, so small parts stay legible.
    ys, xs = np.nonzero(foreground)
    pad = 10
    window = (slice(max(ys.min() - pad, 0), ys.max() + pad + 1),
              slice(max(xs.min() - pad, 0), xs.max() + pad + 1))

    present = [row for row in rows if row["element_id"] in masks]
    absent = [row for row in rows if row["element_id"] not in masks]
    colors = {row["element_id"]: PALETTE[i % len(PALETTE)] for i, row in enumerate(present)}
    # Every element the run used, larger masks first so smaller ones show.
    drawn = [name for name in sorted(used, key=lambda n: -masks[n].sum() if n in masks else 0)
             if name in masks]
    combined = image * 0.45 + 255 * 0.55
    for name in drawn:
        mask = masks[name]
        combined[mask] = combined[mask] * 0.45 + np.array(colors[name]) * 0.55
    combined[foreground & ~binary_erosion(foreground, iterations=1)] = (0, 0, 0)
    combined = combined.astype(np.uint8)[window]
    default_dir = ROOT / "outputs/analysis/element_masks"

    if args.combined_only:
        from matplotlib.patches import Patch

        height = (window[0].stop - window[0].start) / (window[1].stop - window[1].start)
        fig = plt.figure(figsize=(6.0, 6.0 * height + 1.3))
        axis = fig.add_axes([0.02, 1.25 / (6.0 * height + 1.3), 0.96,
                             6.0 * height / (6.0 * height + 1.3) - 0.01])
        axis.imshow(combined)
        axis.set_axis_off()
        order = [row["element_id"] for row in present if row["element_id"] in drawn]
        fig.legend(
            handles=[Patch(facecolor=np.array(colors[n]) / 255 * 0.55 + 0.45 * 0.85,
                           edgecolor=np.array(colors[n]) / 255, label=n) for n in order]
            + [Patch(facecolor="white", edgecolor="black", label="前景マスクの輪郭")],
            loc="lower center", ncol=4, frameon=False, prop=jp,
            bbox_to_anchor=(0.5, 0.0),
        )
        output = (Path(args.output) if args.output else
                  default_dir / f"{run_dir.name}_combined.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        print(output)
        return 0

    panels = len(present) + 1
    columns = min(4, panels)
    lines = math.ceil(panels / columns)
    aspect = (window[0].stop - window[0].start) / (window[1].stop - window[1].start)
    fig, axes = plt.subplots(lines, columns,
                             figsize=(3.6 * columns, (3.4 * aspect + 0.75) * lines + 0.8))
    axes = np.atleast_1d(axes).ravel()

    axes[0].imshow(combined)
    axes[0].set_title(f"使用した要素（{len([n for n in used if n in masks])}）\n黒線＝前景マスク",
                      fontproperties=jp_head)

    for axis, row in zip(axes[1:], present):
        name = row["element_id"]
        axis.imshow(overlay(masks[name], colors[name])[window])
        if name in removed:
            dup = removed[name]
            status = f"重複で除外 → {dup['kept']}（IoU {dup['iou']:.3f}）"
        elif name in used:
            status = f"使用  w = {used[name]['weight']:.3f}  ストローク {used[name]['n_strokes']}"
        else:
            status = "使用せず"
        axis.set_title(
            f"{name}  「{row['noun_phrase']}」\n"
            f"score {row['sam3_score']:.2f}  面積 {row['area_ratio']:.1%}  "
            f"インスタンス {row['n_instances']}\n{status}",
            fontproperties=jp, color="firebrick" if name in removed else "black")
    for axis in axes:
        axis.set_axis_off()
    note = "検出されなかった要素: " + (
        ", ".join(f"{r['element_id']}（score {r['sam3_score']:.2f}）" for r in absent) or "なし")
    fig.suptitle(f"{run_dir.name}   SAM 3 の要素マスク（前景との積、インスタンスの和集合）",
                 fontproperties=FontProperties(fname=CJK_FONT, size=12))
    fig.text(0.01, 0.005, note, fontproperties=jp, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    output = (Path(args.output) if args.output else
              ROOT / "outputs/analysis/element_masks" / f"{run_dir.name}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
