"""Draw the geometry-loss reference contour one run actually used.

Reads the run's cached reference (reference_<key>.npz, the file GeoLoss loaded)
and rebuilds the layers from the cached masks only to name the element each
contour pixel comes from; the rebuild must match the cache pixel for pixel.

Panels: input in the optimisation frame; the reference coloured by element
(with weights); the distance field D_E the position term reads; the reference
under the strokes at the last iteration.

Usage: python tools/render_geo_reference.py RUN_DIR [--output PNG]
(default output: outputs/analysis/geo_reference/<run name>.png)
"""

import argparse
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT))

import semantic_init  # noqa: E402
from losses.geo_loss import _layer_edge, build_reference  # noqa: E402

OPACITY_MIN = 0.25
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
    (152, 223, 138), (255, 152, 150),
]


def load_layers(run_dir, meta, config):
    """(name, mask, weight) as object_sketching.py hands them to build_reference."""
    cache = run_dir
    while cache.name != "" and not (cache / "_semantic_cache").is_dir():
        cache = cache.parent
    entry = cache / "_semantic_cache" / meta["cache_hash"]
    archive = np.load(entry / f"masks_{meta['segmentation_key']}.npz")
    masks = {str(name): archive[f"mask_{i:04d}"]
             for i, name in enumerate(archive["names"])}
    size = (config["render_size"], config["render_size"])
    foreground = semantic_init._mask_to_numpy(config["mask"], size)
    layers = []
    for part in meta["effective_parts"]:
        if not part["in_reference"]:
            continue
        name = part["name"]
        if name == "outline":
            binary = foreground
        else:
            binary = semantic_init._mask_to_numpy(masks[name], size)
            binary = np.logical_and(binary > 0, foreground > 0).astype(np.uint8)
        layers.append((name, binary, part["reference_weight"]))
    return layers, entry / f"reference_{meta['reference_key']}.npz"


SHADE_MODES = (
    ("linear", "線形  0.25 + 0.75ω"),
    ("sqrt", "平方根  0.25 + 0.75√ω"),
    ("relative", "要素内で相対化  外形 1.0、要素 0.25 + 0.55·ω/ω_max"),
)


def shade_opacity(omega, mode, element_max):
    if mode == "linear":
        return OPACITY_MIN + (1.0 - OPACITY_MIN) * omega
    if mode == "sqrt":
        return OPACITY_MIN + (1.0 - OPACITY_MIN) * np.sqrt(omega)
    if omega >= 1.0:  # the outline
        return 1.0
    return OPACITY_MIN + 0.55 * omega / element_max


def shade_compare(run_dir, layers, shown, edge_mask, output):
    """The reference drawn under each omega-to-opacity mapping, side by side."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    jp = FontProperties(fname=CJK_FONT, size=11)
    jp_small = FontProperties(fname=CJK_FONT, size=8)
    omegas = [weight / 3.0 for _, _, weight in layers]
    element_max = max(w for w in omegas if w < 1.0)
    bounds = np.argwhere(shown >= 0)
    (top, left), (bottom, right) = bounds.min(0) - 12, bounds.max(0) + 12
    fig = plt.figure(figsize=(18, 7.8))
    for column, (mode, label) in enumerate(SHADE_MODES):
        image = np.full((*shown.shape, 3), 255, dtype=np.uint8)
        for index, omega in enumerate(omegas):
            grey = int(round(255 * (1.0 - shade_opacity(omega, mode, element_max))))
            image[shown == index] = grey
        axis = fig.add_axes([0.02 + column / 3, 0.30, 0.96 / 3 - 0.02, 0.62])
        axis.imshow(image[max(top, 0):bottom, max(left, 0):right])
        axis.set_axis_off()
        axis.set_title(label, fontproperties=jp)
        # Key: the mapping over omega, with each element marked at its omega.
        key = fig.add_axes([0.06 + column / 3, 0.16, 0.96 / 3 - 0.10, 0.035])
        span = 1.0 if mode != "relative" else element_max
        grid = np.linspace(0, span, 256)
        ramp = [shade_opacity(w, mode, element_max) for w in grid]
        key.imshow((1.0 - np.asarray(ramp))[None, :], cmap="gray", vmin=0, vmax=1,
                   aspect="auto", extent=(0, span, 0, 1))
        key.set_yticks([])
        key.tick_params(labelsize=7)
        key.set_xlabel("ω" + ("（要素のみ、外形は最も濃い）" if mode == "relative" else ""),
                       fontproperties=jp_small, labelpad=1)
        names = []
        for (name, _, _), omega in zip(layers, omegas):
            if omega < 1.0 or mode != "relative":
                x = min(omega, span)
                key.plot([x, x], [1.0, 1.35], color="crimson", lw=0.8, clip_on=False)
                names.append((x, name))
        for rank, (x, name) in enumerate(sorted(names)):
            key.text(x, 1.45 + 0.55 * (rank % 3), name, fontsize=6, rotation=0,
                     ha="center", va="bottom", color="crimson", transform=key.transData,
                     clip_on=False)
        if column == 1:
            key.set_title("濃いほど ω が大きい", fontproperties=jp_small, pad=36)
    fig.suptitle(f"{run_dir.name}   reference contour, |E| = {int(edge_mask.sum())}",
                 fontsize=12)
    fig.savefig(output, dpi=120)
    print(output)
    return 0


def shade_single(run_dir, layers, owner, shown, edge_mask, mode, output):
    """The reference alone, line opacity from omega under one mapping.

    Writes the figure (cropped to the object, lines thickened for display, a
    small key) and a pixel-exact 1-px copy at the canvas size (_raw).
    """
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    omegas = [weight / 3.0 for _, _, weight in layers]
    element_max = max((w for w in omegas if w < 1.0), default=1.0)
    greys = [int(round(255 * (1.0 - shade_opacity(w, mode, element_max)))) for w in omegas]
    suffix = "_shaded" if mode == "linear" else f"_shaded_{mode}"
    output = output.with_name(output.stem + suffix + ".png")
    raw = np.full((*owner.shape, 3), 255, dtype=np.uint8)
    image = np.full((*owner.shape, 3), 255, dtype=np.uint8)
    for index, grey in enumerate(greys):
        raw[owner == index] = grey
        image[shown == index] = grey
    raw_path = output.with_name(output.stem + "_raw.png")
    Image.fromarray(raw).save(raw_path)

    bounds = np.argwhere(shown >= 0)
    (top, left), (bottom, right) = bounds.min(0) - 12, bounds.max(0) + 13
    crop = image[max(top, 0):bottom, max(left, 0):right]
    jp = FontProperties(fname=CJK_FONT, size=9)
    jp_title = FontProperties(fname=CJK_FONT, size=10)
    height = 6.0 * crop.shape[0] / crop.shape[1]
    fig = plt.figure(figsize=(6.0, height + 1.25))
    frac = (height) / (height + 1.25)
    axis = fig.add_axes([0.02, 1.0 - frac - 0.01, 0.96, frac])
    axis.imshow(crop)
    axis.set_axis_off()

    key_y = 0.30 * 1.25 / (height + 1.25)
    key_h = 0.16 / (height + 1.25)
    if mode == "relative":
        key = fig.add_axes([0.16, key_y, 0.52, key_h])
        grid = np.linspace(0, element_max, 256)
        ramp = np.array([shade_opacity(w, mode, element_max) for w in grid])
        key.imshow((1.0 - ramp)[None, :], cmap="gray", vmin=0, vmax=1,
                   aspect="auto", extent=(0, element_max, 0, 1))
        key.set_xticks([0, element_max])
        key.set_xticklabels(["0", f"{element_max:.2f}"], fontsize=8)
        key.set_yticks([])
        key.set_xlabel("要素の ω（画像内の最大値で相対化）", fontproperties=jp, labelpad=1)
        swatch = fig.add_axes([0.74, key_y, 0.06, key_h])
        swatch.imshow([[0.0]], cmap="gray", vmin=0, vmax=1, aspect="auto")
        swatch.set_xticks([])
        swatch.set_yticks([])
        fig.text(0.815, key_y + key_h / 2, "外形（ω = 1）", fontproperties=jp, va="center")
    else:
        key = fig.add_axes([0.25, key_y, 0.5, key_h])
        grid = np.linspace(0, 1, 256)
        ramp = np.array([shade_opacity(w, mode, element_max) for w in grid])
        key.imshow((1.0 - ramp)[None, :], cmap="gray", vmin=0, vmax=1,
                   aspect="auto", extent=(0, 1, 0, 1))
        key.set_xticks([0, 0.5, 1])
        key.set_xticklabels(["ω = 0", "0.5", "1"], fontsize=8)
        key.set_yticks([])
    fig.text(0.5, key_y + key_h + 0.10 / (height + 1.25) + 0.012, "濃いほど ω が大きい",
             fontproperties=jp_title, ha="center", va="bottom")
    fig.savefig(output, dpi=150)
    print(output)
    print(raw_path)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--output")
    parser.add_argument(
        "--reference-only", action="store_true",
        help="write only the reference contour: the coloured panel with its "
             "legend, and a pixel-exact 1-px copy at the canvas size (_raw)",
    )
    parser.add_argument(
        "--black", action="store_true",
        help="with --reference-only: draw every contour pixel in black, no legend",
    )
    parser.add_argument(
        "--shade-by-weight", action="store_true",
        help="with --reference-only: black lines whose opacity is "
             "0.25 + 0.75 * omega, with a small key under the figure",
    )
    parser.add_argument(
        "--shade-compare", action="store_true",
        help="with --reference-only: one figure comparing three omega-to-"
             "opacity mappings (linear, square root, relative to the elements)",
    )
    parser.add_argument(
        "--shade-mode", choices=[mode for mode, _ in SHADE_MODES], default="linear",
        help="omega-to-opacity mapping for --shade-by-weight (see --shade-compare)",
    )
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    config = np.load(run_dir / "config.npy", allow_pickle=True).item()
    layers, reference_path = load_layers(run_dir, meta, config)
    size = (config["render_size"], config["render_size"])

    cached = np.load(reference_path)
    edge_mask = cached["edge_mask"].astype(bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rebuilt = build_reference(
            sorted(((m, w) for _, m, w in layers), key=lambda item: item[1]),
            size=size, min_len=config["geo_min_component_len"],
            blur=config["geo_blur"], rho=config["geo_structure_rho"], device="cpu",
        )
    if not np.array_equal(rebuilt["edge_mask"], edge_mask):
        raise SystemExit("rebuilt reference differs from the cached one")

    # The layer that sets a pixel's weight owns it (the max in build_reference).
    owner = np.full(size, -1, dtype=np.int32)
    best = np.zeros(size, dtype=np.float32)
    for index, (_, mask, weight) in enumerate(layers):
        edge = _layer_edge(mask, size)
        take = edge & (weight > best)
        owner[take] = index
        best[take] = weight
    owner[~edge_mask] = -1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import cairosvg

    frame = run_dir / ("optimization_input.png"
                       if (run_dir / "optimization_input.png").is_file() else "input.png")
    image = np.asarray(Image.open(frame).convert("RGB").resize(size[::-1]))
    from scipy.ndimage import grey_dilation

    colored = np.full((*size, 3), 255, dtype=np.uint8)
    counts = {}
    # Thickened for display only; counts and the data stay one pixel wide.
    # Halos are painted from the lightest layer up, so where two halos meet the
    # heavier one shows, as the max in build_reference decides for the pixels.
    def thicken(width):
        result = np.full(size, -1, dtype=np.int32)
        for index in sorted(range(len(layers)), key=lambda i: layers[i][2]):
            halo = grey_dilation((owner == index).astype(np.uint8), size=(width, width))
            result[halo > 0] = index
        result[owner >= 0] = owner[owner >= 0]
        return result

    shown = thicken(3)
    for index, (name, _, weight) in enumerate(layers):
        colored[shown == index] = PALETTE[index % len(PALETTE)]
        counts[name] = int((owner == index).sum())
    last = max(int(p.stem.replace("svg_iter", "")) for p in
               (run_dir / "svg_logs").glob("svg_iter[0-9]*.svg") if p.stem[8:].isdigit())
    strokes = np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(
        url=str(run_dir / f"svg_logs/svg_iter{last}.svg"),
        output_width=size[1], output_height=size[0], background_color="white",
    ))).convert("L")) < 128

    legend = [
        Patch(color=np.array(PALETTE[i % len(PALETTE)]) / 255,
              label=f"{name}  w={weight / 3.0:.3f}  ({counts[name]} px)")
        for i, (name, _, weight) in enumerate(layers) if counts[name]
    ]
    if args.reference_only:
        output = (Path(args.output) if args.output else
                  ROOT / "outputs/analysis/geo_reference" / f"{run_dir.name}_reference.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.shade_compare:
            return shade_compare(run_dir, layers, thicken(5), edge_mask,
                                 output.with_name(output.stem + "_shade_compare.png"))
        raw = np.full((*size, 3), 255, dtype=np.uint8)
        for index in range(len(layers)):
            raw[owner == index] = (0, 0, 0) if args.black else PALETTE[index % len(PALETTE)]
        if args.black:
            colored = np.full((*size, 3), 255, dtype=np.uint8)
            colored[shown >= 0] = (0, 0, 0)
            output = output.with_name(output.stem + "_black.png")
        if args.shade_by_weight:
            return shade_single(run_dir, layers, owner, thicken(5), edge_mask,
                                args.shade_mode, output)
        raw_path = output.with_name(output.stem + "_raw.png")
        Image.fromarray(raw).save(raw_path)
        fig, axis = plt.subplots(figsize=(7.5, 8.6))
        axis.imshow(colored)
        axis.set_axis_off()
        axis.set_title(f"{run_dir.name}\nreference contour  |E| = {int(edge_mask.sum())}",
                       fontsize=11)
        if not args.black:
            axis.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                        ncol=3, fontsize=8.5, frameon=False)
        fig.tight_layout()
        fig.savefig(output, dpi=130)
        print(output)
        print(raw_path)
        return 0

    fig, axes = plt.subplots(1, 4, figsize=(24, 7.6))
    axes[0].imshow(image)
    axes[0].set_title("input (optimisation frame)")
    axes[1].imshow(colored)
    axes[1].set_title(f"reference contour  |E| = {int(edge_mask.sum())}")
    axes[1].legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=9,
        frameon=False)
    field = axes[2].imshow(cached["D_E"], cmap="magma_r")
    axes[2].contour(cached["D_E"], levels=[4, 16, 36.6], colors="white", linewidths=0.6)
    axes[2].set_title("distance field D_E (px; contours at 4, 16, tau0=36.6)")
    fig.colorbar(field, ax=axes[2], fraction=0.046, pad=0.02)
    overlay = np.full((*size, 3), 255, dtype=np.uint8)
    overlay[shown >= 0] = (170, 170, 170)
    overlay[strokes] = (0, 0, 0)
    axes[3].imshow(overlay)
    axes[3].set_title(f"reference (grey) under strokes at iteration {last}")
    for axis in axes:
        axis.set_axis_off()
    fig.suptitle(f"{run_dir.name}   n={meta['n']}  seed={meta['seed']}  "
                 f"reference_{meta['reference_key']}.npz", fontsize=12)
    fig.tight_layout()
    output = (Path(args.output) if args.output else
              ROOT / "outputs/analysis/geo_reference" / f"{run_dir.name}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    print(output)
    print("pixels by owner:", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
