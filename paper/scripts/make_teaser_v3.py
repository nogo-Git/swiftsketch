"""Figure 1: input + ControlSketch / proposed at n = 32, 24, 16, as vector PDF.

v2 of make_teaser.py: the column headings (n = 32, 24, 16) sit under the
cells instead of above them, in a row of the same height, so the figure keeps
its size.

v3: the circles are dashed (marks_style.dash_pt) and scaled about their
centre by marks_style.radius_scale after the padding, so they do not cover
the strokes of the element. Everything else is as in v2. Default config:
teaser_v3.yaml.

The figure is composed as one SVG with lxml. Each sketch cell is a nested
<svg> whose viewBox is the image's crop on the 512 canvas, and the <path>
elements are copied unchanged from the run's final_svg.svg, so the strokes
stay vector, keep their stored width, and share one crop per image. Only the
input photograph is embedded as a raster. cairosvg turns the SVG into the PDF
and the PNG previews.

F4 is read from paper/fig/candidates/f4_table.csv (Step 2) and cross-checked
against the evaluation CSVs before anything is drawn.

Marks are minimum enclosing circles of the SAM3 element masks stored in the
D0b run's semantic cache (masks_<segmentation_key>.npz), padded by a few px.

    python paper/scripts/make_teaser_v3.py                  # build the figure
    python paper/scripts/make_teaser_v3.py --list-elements  # masks + circles only
"""

import argparse
import base64
import csv
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import cv2
from lxml import etree
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teaser_common as tc  # noqa: E402

DEFAULT_CONFIG = tc.ROOT / "paper/configs/teaser_v3.yaml"
F4_TABLE = tc.ROOT / "paper/fig/candidates/f4_table.csv"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
PT_PER_CM = 72 / 2.54
ROWS = ("kmeans", "d0b")


def el(parent, tag, **attrs):
    node = etree.SubElement(parent, f"{{{SVG_NS}}}{tag}")
    for key, value in attrs.items():
        node.set(key.replace("_", "-") if key != "class_" else "class",
                 str(value))
    return node


def fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------- F4 ---

def load_f4_table():
    """{(condition, n, image_id): f4} from the Step-2 table, cross-checked."""
    table = {}
    with F4_TABLE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            n = int(row["n"])
            table[("kmeans", n, row["image_id"])] = float(row["f4_kmeans"])
            table[("d0b", n, row["image_id"])] = float(row["f4_d0b"])
    source = tc.load_f4()
    for (condition, n, image_id), value in table.items():
        if abs(source[(condition, n)][image_id] - value) > 5e-7:
            raise ValueError(f"f4_table.csv disagrees with the evaluation CSV "
                             f"for {condition} n={n} {image_id}")
    return table


# ------------------------------------------------------------------ marks ---

def element_masks(image_id, n=16):
    """{element: uint8 mask in the ORIGINAL 512 frame} for the D0b run."""
    run = tc.d0b_run_dir(image_id, n)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    cache_root = tc.d0b_run_root(image_id, n) / "_semantic_cache"
    entry = cache_root / meta["cache_hash"]
    path = entry / f"masks_{meta['segmentation_key']}.npz"
    if not path.is_file():
        path = entry / "masks.npz"
    with np.load(path, allow_pickle=False) as archive:
        names = [str(x) for x in archive["names"].tolist()]
        masks = {name: archive[f"mask_{i:04d}"].astype(np.uint8)
                 for i, name in enumerate(names)}
    retained = [p["name"] for p in meta["sam_retained_parts"]]
    masks = {k: v for k, v in masks.items() if k in retained}
    return masks, reframe(run), path


def reframe(run):
    """Map from the optimisation frame to the original frame, or None.

    Same arithmetic as sketch_utils.increase_object_size, which is what
    moves the strokes of final_svg.svg into the original frame.
    """
    args = np.load(run / "config.npy", allow_pickle=True).item()
    args = args if isinstance(args, dict) else vars(args)
    if args.get("scale_w") is None:
        return None
    w, h = float(args["scale_w"]), float(args["scale_h"])
    cx, cy = float(args["original_center_x"]), float(args["original_center_y"])
    size = tc.CANVAS

    def apply(x, y, r):
        x = ((x / size * 2 - 1) / w + 1) / 2 * size + cx * size - size / 2
        y = ((y / size * 2 - 1) / h + 1) / 2 * size + cy * size - size / 2
        return x, y, r / min(w, h)
    return apply


def circles(mask, mode, padding, min_area, transform):
    """[(x, y, r, area)] minimum enclosing circles, padded, original frame."""
    binary = (mask > 0).astype(np.uint8)
    if mode == "union":
        groups = [binary]
    else:
        count, labels = cv2.connectedComponents(binary)
        groups = [(labels == i).astype(np.uint8) for i in range(1, count)]
    out = []
    for group in groups:
        area = int(group.sum())
        if area < (min_area if mode == "components" else 1):
            continue
        ys, xs = np.nonzero(group)
        points = np.stack([xs, ys], 1).astype(np.float32)
        (x, y), r = cv2.minEnclosingCircle(points)
        r += padding
        if transform is not None:
            x, y, r = transform(x, y, r)
        out.append((float(x), float(y), float(r), area))
    return out


def list_elements(config, out_dir):
    style = config["marks_style"]
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 14)
    palette = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
               (145, 30, 180), (70, 240, 240), (240, 50, 230), (128, 128, 0)]
    for obj in config["objects"]:
        image_id = obj["image_id"]
        masks, transform, path = element_masks(image_id)
        print(f"{image_id}: {path.relative_to(tc.ROOT)}  "
              f"reframed={'yes' if transform else 'no'}")
        rows = []
        overlay = Image.open(tc.input_png(image_id)).convert("RGB")
        overlay = Image.blend(overlay, Image.new("RGB", overlay.size, "white"),
                              0.35)
        draw = ImageDraw.Draw(overlay)
        for index, (name, mask) in enumerate(masks.items()):
            color = palette[index % len(palette)]
            tint = Image.new("RGB", overlay.size, color)
            overlay = Image.composite(
                Image.blend(overlay, tint, 0.35), overlay,
                Image.fromarray((mask > 0).astype(np.uint8) * 255))
            draw = ImageDraw.Draw(overlay)
            n_comp = cv2.connectedComponents((mask > 0).astype(np.uint8))[0] - 1
            union = circles(mask, "union", style["padding_px"], 1, transform)
            comps = circles(mask, "components", style["padding_px"],
                            style["min_area_px"], transform)
            for mode, found in (("union", union), ("components", comps)):
                for k, (x, y, r, area) in enumerate(found):
                    rows.append({"image_id": image_id, "element": name,
                                 "mode": mode, "index": k,
                                 "area_px": area,
                                 "area_frac": round(area / tc.CANVAS ** 2, 5),
                                 "n_components": n_comp,
                                 "cx": round(x, 1), "cy": round(y, 1),
                                 "r": round(r, 1)})
            x, y, r, _ = union[0]
            draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=2)
            draw.text((x - r, max(y - r - 16, 0)), name, fill=color, font=font)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"teaser_elements_{image_id}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        overlay.save(out_dir / f"teaser_elements_{image_id}.png")
        for row in rows:
            print("  {element:6s} {mode:10s} #{index} area={area_px:6d} "
                  "({area_frac:.4f})  comps={n_components}  "
                  "circle=({cx:6.1f},{cy:6.1f}) r={r:5.1f}".format(**row))
        print(f"  -> {csv_path.relative_to(tc.ROOT)}")


# ----------------------------------------------------------------- layout ---

def crop_of(obj):
    if obj.get("crop", "auto") == "auto":
        return tc.common_crop(obj["image_id"], obj.get("crop_margin_px", 12))
    x, y, side = obj["crop"]
    return int(x), int(y), int(side), int(side)


def sketch_paths(svg_path, stroke_width):
    tree = etree.parse(str(svg_path))
    paths = tree.getroot().findall(f".//{{{SVG_NS}}}path")
    if not paths:
        raise ValueError(f"no <path> in {svg_path}")
    widths = set()
    for path in paths:
        if stroke_width is not None:
            path.set("stroke-width", str(stroke_width))
        widths.add(path.get("stroke-width"))
    return paths, widths


def input_data_uri(image_id, crop):
    x, y, side, _ = crop
    image = Image.open(tc.input_png(image_id)).convert("RGB")
    image = image.crop((x, y, x + side, y + side))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(
        buffer.getvalue()).decode("ascii")


def build_svg(config, f4):
    lay, labels = config["layout"], config["labels"]
    style = config["marks_style"]
    width = lay["width_cm"] * PT_PER_CM
    gap, label_w = lay["gap_pt"], lay["row_label_pt"]
    cell = (width - label_w - 4 * gap) / 4
    show_scores = lay.get("show_scores", True)
    # With the F4 line hidden, the rows sit a gap apart and the cells keep
    # the width-limited size; the input label keeps its own line.
    score_h = lay["score_h_pt"] if show_scores else 0.0
    input_label_h = lay["score_h_pt"]
    header_h = lay["header_pt"]
    block_h = 2 * (cell + score_h) + gap
    n_obj = len(config["objects"])
    body_h = n_obj * block_h + (n_obj - 1) * lay["object_gap_pt"]
    height = body_h + header_h

    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap={None: SVG_NS,
                                                     "xlink": XLINK_NS})
    root.set("width", f"{width:.3f}pt")
    root.set("height", f"{height:.3f}pt")
    root.set("viewBox", f"0 0 {width:.3f} {height:.3f}")
    el(root, "rect", x=0, y=0, width=f"{width:.3f}", height=f"{height:.3f}",
       fill="white")
    font = {"font_family": lay["font_family"], "fill": "black"}

    def col_x(col):
        return label_w + gap + col * (cell + gap)

    # "n = 32" as in fig:qualitative: an italic n and "= 32" in the math font,
    # as two elements because cairosvg does not advance after a <tspan>.
    # The heading row is under the cells; its baseline keeps the distance from
    # the top of the row that it had above the cells (header_h - 3).
    header_y = body_h + header_h - 3
    math = {"font_family": lay.get("math_font", lay["font_family"]),
            "fill": "black", "font_size": lay["label_pt"]}
    for col, n in enumerate(tc.STROKE_COUNTS, start=1):
        xc, fs = col_x(col) + cell / 2, lay["label_pt"]
        text = el(root, "text", x=fmt(xc - 0.95 * fs), y=fmt(header_y),
                  text_anchor="end", font_style="italic", **math)
        text.text = "n"
        text = el(root, "text", x=fmt(xc - 0.7 * fs), y=fmt(header_y),
                  text_anchor="start", **math)
        text.text = f"= {n}"

    records, circle_records = [], []
    for index, obj in enumerate(config["objects"]):
        image_id = obj["image_id"]
        crop = crop_of(obj)
        cx0, cy0, side, _ = crop
        top = index * (block_h + lay["object_gap_pt"])
        scale = cell / side      # pt per canvas px in this object's cells

        # Input photograph, vertically centred on the two sketch rows.
        in_y = top + (block_h - cell - input_label_h) / 2
        image = el(root, "image", x=fmt(col_x(0)), y=fmt(in_y),
                   width=fmt(cell), height=fmt(cell),
                   preserveAspectRatio="none")
        image.set(f"{{{XLINK_NS}}}href", input_data_uri(image_id, crop))
        text = el(root, "text", x=fmt(col_x(0) + cell / 2),
                  y=fmt(in_y + cell + input_label_h - 2.5),
                  text_anchor="middle",
                  font_size=lay["label_pt"], **font)
        text.text = labels["input"]

        marks = mark_circles(obj, config, scale)
        for row, condition in enumerate(ROWS):
            y = top + row * (cell + score_h + gap)
            label = el(root, "text", x=fmt(label_w - 3), y=fmt(y + cell / 2),
                       text_anchor="middle", font_size=lay["label_pt"],
                       transform=f"rotate(-90 {fmt(label_w - 3)} "
                                 f"{fmt(y + cell / 2)})", **font)
            label.text = labels[condition]
            for col, n in enumerate(tc.STROKE_COUNTS, start=1):
                x = col_x(col)
                inner = el(root, "svg", x=fmt(x), y=fmt(y), width=fmt(cell),
                           height=fmt(cell),
                           viewBox=f"{cx0} {cy0} {side} {side}",
                           overflow="hidden")
                el(inner, "rect", x=cx0, y=cy0, width=side, height=side,
                   fill="white")
                group = el(inner, "g")
                paths, widths = sketch_paths(
                    tc.sketch_svg(condition, image_id, n),
                    lay.get("stroke_width"))
                for path in paths:
                    group.append(path)
                dash = " ".join(fmt(d / scale)
                                for d in style.get("dash_pt") or [])
                for mark in marks.get((condition, n), []):
                    cx, cy, r = mark["circle"]
                    circle = el(inner, "circle", cx=fmt(cx), cy=fmt(cy),
                                r=fmt(r), fill="none", stroke=style["color"],
                                stroke_width=fmt(style["width_pt"] / scale))
                    if dash:
                        circle.set("stroke-dasharray", dash)
                    circle_records.append({"image_id": image_id,
                                           "condition": condition, "n": n,
                                           **mark})
                el(root, "rect", x=fmt(x), y=fmt(y), width=fmt(cell),
                   height=fmt(cell), fill="none", stroke=lay["frame_color"],
                   stroke_width=lay["frame_width_pt"])
                value = f4[(condition, n, image_id)]
                if show_scores:
                    score = el(root, "text", x=fmt(x + cell / 2),
                               y=fmt(y + cell + score_h - 2.5),
                               text_anchor="middle",
                               font_size=lay["score_pt"], class_="f4", **font)
                    score.set("data-key", f"{condition}|{n}|{image_id}")
                    score.text = labels["score_format"].format(value)
                records.append({"image_id": image_id, "condition": condition,
                                "n": n, "f4": value,
                                "crop": crop, "stroke_widths": widths,
                                "line_pt": sorted(float(w) * scale
                                                  for w in widths)})
    geometry = {"width_pt": width, "height_pt": height, "cell_pt": cell,
                "circles": circle_records, "show_scores": show_scores}
    return root, records, geometry


def mark_circles(obj, config, scale):
    """{(condition, n): [mark]} for one object.

    A mark names one element (`element: eyes`) or several (`elements: [eyes,
    nose, mouth]`); several are merged into one mask before the circle is
    fitted, so they share a single circle. `cells: default` or no `cells`
    uses marks_default_cells. The padded circle is scaled about its centre by
    marks_style.radius_scale (v3). A circle whose printed diameter would be
    below marks_style.min_diameter_mm is grown about its centre to that
    diameter.
    `scale` is pt per canvas px in this object's cells.
    """
    style = config["marks_style"]
    default = [tuple(c) for c in config.get("marks_default_cells", [])]
    min_d_pt = style.get("min_diameter_mm", 0) / 10 * PT_PER_CM
    if not obj.get("marks"):
        return {}
    masks, transform, _ = element_masks(obj["image_id"])
    out = {}
    for mark in obj["marks"]:
        names = mark.get("elements") or [mark["element"]]
        missing = [name for name in names if name not in masks]
        if missing:
            raise KeyError(f"{obj['image_id']}: no mask for {missing}; "
                           f"available: {', '.join(masks)}")
        merged = np.zeros_like(masks[names[0]])
        for name in names:
            merged |= (masks[name] > 0).astype(np.uint8)
        found = circles(merged, mark.get("mode", style["mode"]),
                        mark.get("padding_px", style["padding_px"]),
                        style["min_area_px"], transform)
        cells = mark.get("cells", "default")
        cells = default if cells == "default" else [tuple(c) for c in cells]
        for x, y, r, _ in found:
            padded = r
            r = fitted = r * style.get("radius_scale", 1.0)
            if 2 * r * scale < min_d_pt:
                r = min_d_pt / 2 / scale
            entry = {"elements": "+".join(names), "circle": (x, y, r),
                     "r_padded_px": padded,
                     "r_fitted_px": fitted, "enlarged": r > fitted,
                     "diameter_cm": 2 * r * scale / PT_PER_CM}
            for cell in cells:
                out.setdefault((cell[0], int(cell[1])), []).append(entry)
    return out


# ------------------------------------------------------------------ fonts ---

def pin_regular_weight(family):
    """Make cairo use the Regular face of `family`, as fig:qualitative does.

    cairo asks fontconfig for weight "medium" when the SVG says normal, so on
    a machine with NotoSansCJK-Medium.ttc installed the labels come out in
    Medium, while the machine that built fig:qualitative has no Medium face
    and uses Regular. A temporary fonts.conf, loaded before cairo starts,
    rewrites that request to Regular for this one family.
    """
    base = os.environ.get("FONTCONFIG_FILE")
    if base is None:
        local = Path(sys.prefix) / "etc/fonts/fonts.conf"
        base = str(local if local.is_file() else "/etc/fonts/fonts.conf")
    conf = (
        '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
        f'<fontconfig>\n  <include ignore_missing="yes">{base}</include>\n'
        '  <match target="pattern">\n'
        f'    <test name="family"><string>{family}</string></test>\n'
        '    <test name="weight" compare="eq"><const>medium</const></test>\n'
        '    <edit name="weight" mode="assign"><const>regular</const></edit>\n'
        '  </match>\n</fontconfig>\n')
    handle = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
    with handle:
        handle.write(conf)
    os.environ["FONTCONFIG_FILE"] = handle.name


# ------------------------------------------------------------------ check ---

def verify(svg_path, pdf_path, records, f4, n_objects, geometry):
    tree = etree.parse(str(svg_path))
    texts = tree.getroot().findall(f".//{{{SVG_NS}}}text[@class='f4']")
    mismatches = 0
    for node in texts:
        condition, n, image_id = node.get("data-key").split("|")
        expected = f"{f4[(condition, int(n), image_id)]:.3f}"
        if expected not in node.text:
            mismatches += 1
    if geometry["show_scores"]:
        print(f"F4 labels checked against f4_table.csv: {len(texts)} labels, "
              f"{mismatches} mismatches")
    else:
        stray = [t.text for t in tree.getroot().iter(f"{{{SVG_NS}}}text")
                 if t.text and "F4" in t.text]
        mismatches = len(texts) + len(stray)
        print(f"F4 labels hidden: {len(texts)} score labels and "
              f"{len(stray)} texts containing 'F4' in the figure")
    cell_cm = geometry["cell_pt"] / PT_PER_CM
    for c in geometry["circles"]:
        x, y, r = c["circle"]
        fitted_cm = c["diameter_cm"] * c["r_fitted_px"] / r
        print(f"circle {c['image_id']} {c['condition']} n={c['n']} "
              f"[{c['elements']}]: centre ({x:.1f}, {y:.1f}) px, "
              f"r {r:.1f} px (padded {c['r_padded_px']:.1f} px) -> "
              f"diameter {c['diameter_cm']:.3f} cm "
              f"(fitted {fitted_cm:.3f} cm"
              f"{', enlarged to the minimum' if c['enlarged'] else ''}; "
              f"cell {cell_cm:.2f} cm)")
    for image_id in sorted({r["image_id"] for r in records}):
        rows = [r for r in records if r["image_id"] == image_id]
        crops = {r["crop"] for r in rows}
        widths = set().union(*(r["stroke_widths"] for r in rows))
        line = sorted({round(w, 3) for r in rows for w in r["line_pt"]})
        print(f"{image_id}: crops in its 6 cells {crops}; stroke-width in SVG "
              f"{sorted(widths)}; printed line width {line} pt")
    images = subprocess.run(["pdfimages", "-list", str(pdf_path)],
                            capture_output=True, text=True).stdout
    n_raster = max(len(images.strip().splitlines()) - 2, 0)
    print(f"raster images in PDF: {n_raster} (expected {n_objects}: the "
          f"input photographs; every sketch is vector)")
    return mismatches == 0 and n_raster == n_objects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--list-elements", action="store_true",
                        help="report element masks and circles, then stop")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tc.configure(config.get("runs"))
    out = config["output"]
    resolve = lambda key: tc.ROOT / out[key]  # noqa: E731

    if args.list_elements:
        list_elements(config, resolve("pdf").parent)
        return 0

    if config["layout"].get("regular_weight", True):
        pin_regular_weight(config["layout"]["font_family"])
    import cairosvg
    f4 = load_f4_table()
    root, records, geometry = build_svg(config, f4)
    svg_path = resolve("svg")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(root).write(str(svg_path), xml_declaration=True,
                                  encoding="utf-8", pretty_print=True)
    cairosvg.svg2pdf(url=str(svg_path), write_to=str(resolve("pdf")))
    for key, dpi_key in (("preview_png", "preview_dpi"),
                         ("preview_8cm_png", "preview_8cm_dpi")):
        dpi = out[dpi_key]
        cairosvg.svg2png(url=str(svg_path), write_to=str(resolve(key)),
                         output_width=int(round(geometry["width_pt"] * dpi / 72)),
                         output_height=int(round(geometry["height_pt"] * dpi / 72)),
                         background_color="white")
    print(f"figure {geometry['width_pt'] / PT_PER_CM:.2f} x "
          f"{geometry['height_pt'] / PT_PER_CM:.2f} cm, cell "
          f"{geometry['cell_pt'] / PT_PER_CM:.2f} cm")
    for key in ("pdf", "svg", "preview_png", "preview_8cm_png"):
        print("wrote", out[key])
    ok = verify(svg_path, resolve("pdf"), records, f4,
                len(config["objects"]), geometry)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
