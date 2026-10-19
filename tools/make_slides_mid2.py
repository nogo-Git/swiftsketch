"""Slide images for the interim presentation (second set), outputs/slides_mid2/.

Three kinds of figure, n = 16, seed 0, no text in any image:

A  strokes leaving the contour (run with GPU first:
   ControlSketch/run_slides_mid2_snapshots.sh, snapshots in
   outputs/slides_mid2/runs/{C3,D0b}_n16_s0/). For every image of A_IMAGES:
     a_<image>_seq.png          C3 (proposed initialization, geometry loss off)
                                at iterations 0 / 250 / 1000 / 2000, side by side;
                                the part contours of the initialization in light
                                grey under the strokes, strokes black, the
                                strokes that leave their contour red
     a_<image>_zoom_<it>.png    the square around the red strokes, one image per
                                saved iteration (0, 100, 250, 500, 1000, 2000), the
                                same square for every iteration
     a_<image>_geo_2000.png     the proposed method (geometry loss on), iteration
                                2000, over the rectangle of _seq, the same
                                strokes red; a_<image>_geo_2000_zoom.png the square
   Iteration 0 is the initial placement (snapshots/svg_init.svg, before the
   first update); iteration k > 0 is snapshots/svg_iter<k>.svg (after the update
   of loop index k, the naming of svg_logs/). The red strokes: initially on the
   contour of their assigned part (4 px retention >= 0.8 and mean distance
   <= 3 px), at iteration 2000 at a mean distance >= 10 px; the farthest one and
   up to two more of the same part, while the squares stay one part in size.
   The square holds the red strokes at every saved iteration of both conditions.
   a_summary.csv: per image the red strokes, their part, the distances to the
   contour of that part (C3 at 0 and 2000, proposed at 2000) and to the nearest
   contour of any part (at 2000), and the comparison of iteration 2000 with the
   existing runs.
B  geometry loss removed (existing outputs): b_<image>.png = input | C3 | proposed.
   b_candidates.csv: F4 of both and the difference (proposed - C3).
C  ControlSketch vs proposed (existing outputs): c_<image>.png = input |
   ControlSketch | proposed. c_candidates.csv: the reason for each image.
contact_A.png, contact_B.png, contact_C.png: one row per candidate in the order
of the CSV, no text.

Rendering: the strokes are drawn from the SVG paths (stroke width 5.0 in the
512 x 512 SVG units, round caps) on white; the input (512 x 512 raster) is
upscaled with Lanczos. Every image of one figure shares one rectangle: the
non-white pixels of all of them plus an 8 px margin (512 units), scaled by
max(2, 1024 / shorter side), so the 512 canvas is drawn at 1024 or more and
the shorter side of every tile is at least 1024 px. Tiles are 4 % of their
height apart; the input tile has a 2 px #BFBFBF frame (scaled).

Resume: an image whose files all exist is skipped; files are written to a
temporary name and renamed. Files outside outputs/slides_mid2/ are only read.

spares/ holds the same files (a_*, a_summary.csv, contact_A.png) for A_SPARES.

Usage: python tools/make_slides_mid2.py {a,b,c,all}
"""

import csv
import io
import json
import re
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
from semantic_stroke_analysis import distances_to_contours, sample_bezier_path  # noqa: E402

OUT = ROOT / "outputs/slides_mid2"
RUNS = OUT / "runs"
REVIEW = ROOT / "outputs/review_c2c3"
EXISTING_C3 = REVIEW / "runs/C3_n16_s0"
PER_IMAGE = REVIEW / "analysis/per_image.csv"
SIZE = 512
MARGIN = 8.0
MIN_SIDE = 1024
STROKE_W = 5.0
INK = 250
GAP = 0.04
FRAME = (0xBF, 0xBF, 0xBF)
CONTOUR = "#D0D0D0"
CONTOUR_W = 3.0
RED = "#E00000"

A_ITERS = (0, 100, 250, 500, 1000, 2000)
A_SEQ = (0, 250, 1000, 2000)
# Chosen from the existing C3 runs (semantic_stroke_analysis.csv, steps 0 and
# 2000): horse and airplane first, every image of those classes with a stroke
# on its contour at step 0 and >= 10 px away at 2000, then the farthest of the
# other classes as spares. All twelve were re-run; in the re-run airplane_5 has
# no such stroke, so the eight below are the seven horse/airplane images and the
# spare that moved farthest, in decreasing order of the re-run distance at 2000
# (bicycle_10, the one class other than horse/airplane, last).
A_IMAGES = ("horse_8", "horse_10", "airplane_4", "airplane_3", "horse_3",
            "airplane_7", "airplane_0", "bicycle_10")
A_SPARES = ("airplane_5", "rabbit_0", "guitar_0", "house_15")
ON_RETENTION, ON_DIST, OFF_DIST = 0.8, 3.0, 10.0
MAX_RED, MAX_ZOOM = 3, 200.0
ZOOM_MARGIN, ZOOM_MIN = 24.0, 96.0

B_COUNT = 10
B_EXCLUDE = ("flower", "teapot")
C_IMAGES = (
    ("flower_5", "ControlSketch では花びらが放射状の短い線に崩れているが、提案手法では花びらの外形と中心の円が閉じた輪郭として残る"),
    ("rabbit_1", "ControlSketch では片耳の輪郭と胸から前足の線が欠けているが、提案手法では両耳と胴体の輪郭が閉じている"),
    ("flower_1", "ControlSketch では花の外形と茎が消えて花びらの断片だけだが、提案手法では花の外形・中心・茎が残る"),
    ("guitar_7", "ControlSketch ではネックとヘッドが途切れた短い線だが、提案手法ではネックが平行な 2 本の線（細長い長方形）として残る"),
    ("fish_10", "ControlSketch では体の輪郭が途切れ背びれ・尾びれがばらばらだが、提案手法では体の外形・尾びれ・背びれがつながって残る"),
    ("house_21", "ControlSketch では屋根が平らな箱になり扉・窓がないが、提案手法では尖った屋根の破風と扉の輪郭が残る"),
    ("elephant_3", "ControlSketch では鼻の輪郭がほぼ再現されない（鼻の輪郭再現率 0.08）が、提案手法では垂れ下がる鼻と牙の輪郭が残る（同 0.82）"),
    ("rabbit_4", "ControlSketch では耳が細く胴体の輪郭が開いているが、提案手法では両耳の形と丸い胴体の外形が閉じている"),
)


# ---------------------------------------------------------------- drawing
def svg_paths(path):
    """[(d, stroke-width)] of every <path> of a pydiffvg SVG."""
    text = Path(path).read_text(encoding="utf-8")
    paths = re.findall(r'<path\b[^>]*\bd="([^"]*)"[^>]*\bstroke-width="([^"]*)"', text)
    return [(d, float(w)) for d, w in paths]


def path_points(d):
    return np.array([float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", d)]).reshape(-1, 2)


def render(box, size, paths=(), red=(), contours=()):
    """Draw over box = (x0, y0, w, h) in 512 units at size = (W, H).

    paths: [(d, width)], those whose index is in red in RED, the rest black.
    contours: [(points, closed)] in light grey under the strokes. Everything
    outside the 512 canvas stays white, as in final_sketch.png."""
    x0, y0, w, h = box
    body = [f'<clipPath id="c"><rect x="0" y="0" width="{SIZE}" height="{SIZE}"/></clipPath>',
            '<g clip-path="url(#c)">']
    for points, closed in contours:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        tag = "polygon" if closed else "polyline"
        body.append(f'<{tag} points="{pts}" fill="none" stroke="{CONTOUR}" '
                    f'stroke-width="{CONTOUR_W}" stroke-linejoin="round" stroke-linecap="round"/>')
    order = [i for i in range(len(paths)) if i not in red] + [i for i in range(len(paths)) if i in red]
    for i in order:
        d, width = paths[i]
        color = RED if i in red else "#000000"
        body.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                    'stroke-linecap="round" stroke-linejoin="round"/>')
    body.append("</g>")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" '
           f'viewBox="{x0} {y0} {w} {h}">' + "".join(body) + "</svg>")
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size[0],
                           output_height=size[1], background_color="white")
    return Image.open(io.BytesIO(png)).convert("RGB")


def crop_raster(image, box, size):
    x0, y0, w, h = box
    pad = int(np.ceil(max(w, h)))
    canvas = Image.new("RGB", (image.width + 2 * pad, image.height + 2 * pad), "white")
    canvas.paste(image, (pad, pad))
    return canvas.resize(size, Image.LANCZOS,
                         box=(x0 + pad, y0 + pad, x0 + pad + w, y0 + pad + h))


def ink_mask(image):
    return np.asarray(image.convert("L").resize((SIZE, SIZE))) < INK


def shared_box(masks, margin=MARGIN):
    """Rectangle (512 units) around the non-white pixels of every mask, and its size."""
    ink = np.zeros((SIZE, SIZE), dtype=bool)
    for mask in masks:
        ink |= mask
    ys, xs = np.nonzero(ink)
    left, top = max(xs.min() - margin, 0.0), max(ys.min() - margin, 0.0)
    right, bottom = min(xs.max() + 1 + margin, SIZE), min(ys.max() + 1 + margin, SIZE)
    return box_and_size((left, top, right - left, bottom - top))


def box_and_size(box):
    k = max(2.0, MIN_SIDE / min(box[2], box[3]))
    return box, (int(round(box[2] * k)), int(round(box[3] * k)))


def strip(tiles, framed=()):
    """Tiles side by side, GAP of the height apart, framed tiles get a frame."""
    height = max(t.height for t in tiles)
    gap = int(round(GAP * height))
    width = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    frame_w = max(2, int(round(2 * height / 1024)))
    x = 0
    for i, tile in enumerate(tiles):
        y = (height - tile.height) // 2
        canvas.paste(tile, (x, y))
        if i in framed:
            draw.rectangle([x, y, x + tile.width - 1, y + tile.height - 1],
                           outline=FRAME, width=frame_w)
        x += tile.width + gap
    return canvas


def contact(rows, height=240, gap=12):
    """One row of thumbnails per candidate, no text."""
    thumbs = [[t.resize((max(1, round(t.width * height / t.height)), height), Image.LANCZOS)
               for t in row] for row in rows]
    widths = [sum(t.width for t in row) + gap * (len(row) - 1) for row in thumbs]
    sheet = Image.new("RGB", (max(widths) + 2 * gap, len(rows) * (height + gap) + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(thumbs):
        x, y = gap, gap + r * (height + gap)
        for t in row:
            sheet.paste(t, (x, y))
            draw.rectangle([x - 1, y - 1, x + t.width, y + height], outline=(200, 200, 200))
            x += t.width + gap
    return sheet


def save(image, path):
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    image.save(tmp)
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def all_exist(paths):
    return all(p.exists() for p in paths)


# ---------------------------------------------------------------- B and C
def per_image():
    table = {}
    with PER_IMAGE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            table[(row["image"], row["cond"])] = row
    return table


def triple(table, image, conds, out_path):
    """input | sketch of conds[0] | sketch of conds[1], one shared rectangle."""
    runs = [Path(table[(image, c)]["sketch"]).parent for c in conds]
    source = Image.open(runs[-1] / "input.png").convert("RGB")
    sketches = [Image.open(run / "final_sketch.png").convert("RGB") for run in runs]
    box, size = shared_box([ink_mask(source)] + [ink_mask(s) for s in sketches])
    tiles = [crop_raster(source, box, size)]
    tiles += [render(box, size, svg_paths(run / "final_svg.svg")) for run in runs]
    if not out_path.exists():
        save(strip(tiles, framed=(0,)), out_path)
    return tiles, runs


def make_b():
    table = per_image()
    images = sorted({i for i, _ in table})
    rows = []
    for image in images:
        if image.split("_")[0] in B_EXCLUDE:
            continue
        f_p, f_c3 = float(table[(image, "proposed")]["F4"]), float(table[(image, "C3")]["F4"])
        rows.append({"image": image, "F4_proposed": round(f_p, 4), "F4_C3": round(f_c3, 4),
                     "F4_diff": round(f_p - f_c3, 4)})
    rows.sort(key=lambda r: -r["F4_diff"])
    rows = rows[:B_COUNT]
    sheet = []
    for rank, row in enumerate(rows, 1):
        tiles, runs = triple(table, row["image"], ("C3", "proposed"), OUT / f"b_{row['image']}.png")
        row.update({"rank": rank, "seed": 0, "n": 16,
                    "run_C3": str(runs[0].relative_to(ROOT)),
                    "run_proposed": str(runs[1].relative_to(ROOT))})
        sheet.append(tiles)
        print(f"b {rank:2d} {row['image']:12s} F4 {row['F4_proposed']:.3f} - "
              f"{row['F4_C3']:.3f} = {row['F4_diff']:+.3f}")
    write_csv(OUT / "b_candidates.csv", rows)
    if not (OUT / "contact_B.png").exists():
        save(contact(sheet), OUT / "contact_B.png")


def make_c():
    table = per_image()
    rows, sheet = [], []
    for rank, (image, reason) in enumerate(C_IMAGES, 1):
        tiles, runs = triple(table, image, ("CS", "proposed"), OUT / f"c_{image}.png")
        rows.append({"rank": rank, "image": image, "seed": 0, "n": 16,
                     "F4_controlsketch": round(float(table[(image, "CS")]["F4"]), 4),
                     "F4_proposed": round(float(table[(image, "proposed")]["F4"]), 4),
                     "run_controlsketch": str(runs[0].relative_to(ROOT)),
                     "run_proposed": str(runs[1].relative_to(ROOT)), "reason": reason})
        sheet.append(tiles)
        print(f"c {rank} {image}")
    write_csv(OUT / "c_candidates.csv", rows)
    if not (OUT / "contact_C.png").exists():
        save(contact(sheet), OUT / "contact_C.png")


# ---------------------------------------------------------------- A
def run_dir(tag, image):
    cls = image.rsplit("_", 1)[0]
    return RUNS / tag / cls / image / f"{image}_16_strokes_{tag}"


def snapshot(run, it):
    name = "svg_init.svg" if it == 0 else f"svg_iter{it}.svg"
    return run / "snapshots" / name


def stroke_distances(paths, parts, contours):
    out = []
    for (d, _), part in zip(paths, parts):
        pts = path_points(d)
        sampled = sample_bezier_path(pts, np.array([len(pts) - 2]), num_samples=100)
        dist = distances_to_contours(sampled, contours.get(part, []))
        out.append((float(dist.mean()), float(np.mean(dist <= 4.0))))
    return out


def bbox(points_list):
    pts = np.concatenate(points_list)
    return pts.min(0), pts.max(0)


def compare_existing(new_svg, old_svg):
    """(identical bytes, max |difference| of control points in px, mean)."""
    if not old_svg.exists():
        return "", "", ""
    same = new_svg.read_bytes() == old_svg.read_bytes()
    a = np.concatenate([path_points(d) for d, _ in svg_paths(new_svg)])
    b = np.concatenate([path_points(d) for d, _ in svg_paths(old_svg)])
    diff = np.abs(a - b) if a.shape == b.shape else np.array([np.nan])
    return same, round(float(diff.max()), 4), round(float(diff.mean()), 4)


def choose_red(paths0, paths_end, parts, contours):
    d0 = stroke_distances(paths0, parts, contours)
    d1 = stroke_distances(paths_end, parts, contours)
    stats = [{"stroke": i, "part": parts[i], "dist_0": d0[i][0], "ret4_0": d0[i][1],
              "dist_2000": d1[i][0], "ret4_2000": d1[i][1]} for i in range(len(parts))]
    moved = [s for s in stats if s["ret4_0"] >= ON_RETENTION and s["dist_0"] <= ON_DIST
             and s["dist_2000"] >= OFF_DIST]
    moved.sort(key=lambda s: -s["dist_2000"])
    return moved, stats


def make_a(images, out=OUT):
    table = per_image()
    out.mkdir(parents=True, exist_ok=True)
    rows, sheet = [], []
    for image in images:
        c3, geo = run_dir("C3_n16_s0", image), run_dir("D0b_n16_s0", image)
        needed = [snapshot(r, it) for r in (c3, geo) for it in A_ITERS]
        if not all_exist(needed + [c3 / "snapshots/parts.json", c3 / "final_svg.svg",
                                   geo / "final_svg.svg"]):
            print(f"a {image}: runs not finished, skipped")
            continue
        info = json.loads((c3 / "snapshots/parts.json").read_text(encoding="utf-8"))
        parts = info["stroke_parts"]
        contours = {p: [{"points": np.array(c["points"]), "closed": c["closed"]} for c in cs]
                    for p, cs in info["part_contours"].items()}
        states = {it: svg_paths(snapshot(c3, it)) for it in A_ITERS}
        geo_end = svg_paths(snapshot(geo, 2000))
        widths = {w for p in list(states.values()) + [geo_end] for _, w in p}
        if widths != {STROKE_W}:
            raise SystemExit(f"{image}: stroke widths {widths}")
        moved, stats = choose_red(states[0], states[2000], parts, contours)
        if not moved:
            print(f"a {image}: no stroke leaves its contour in the re-run")
            rows.append({"image": image, "red_strokes": "", "note": "no stroke left its contour"})
            continue
        red, part = [moved[0]["stroke"]], moved[0]["part"]
        traj = lambda i: [path_points(states[it][i][0]) for it in A_ITERS]  # noqa: E731
        for s in moved[1:]:
            if len(red) >= MAX_RED or s["part"] != part:
                continue
            lo, hi = bbox([p for i in red + [s["stroke"]] for p in traj(i)])
            if max(hi - lo) + 2 * ZOOM_MARGIN <= MAX_ZOOM:
                red.append(s["stroke"])
        # the square also holds the red strokes of the proposed method at 2000
        lo, hi = bbox([p for i in red for p in traj(i)]
                      + [path_points(geo_end[i][0]) for i in red])
        centre, side = (lo + hi) / 2, max(max(hi - lo) + 2 * ZOOM_MARGIN, ZOOM_MIN)
        zoom_box = (float(centre[0] - side / 2), float(centre[1] - side / 2), float(side), float(side))
        zoom_size = (MIN_SIDE, MIN_SIDE)

        # verify initial placement equal in both conditions (same strokes red)
        geo_init = svg_paths(snapshot(geo, 0))
        init_diff = float(np.max(np.abs(
            np.concatenate([path_points(d) for d, _ in states[0]])
            - np.concatenate([path_points(d) for d, _ in geo_init]))))

        outline = [(c["points"], c["closed"]) for p in sorted(set(parts))
                   for c in contours.get(p, [])]
        masks = [ink_mask(render((0, 0, SIZE, SIZE), (SIZE, SIZE), states[it], contours=outline))
                 for it in A_SEQ]
        masks.append(ink_mask(render((0, 0, SIZE, SIZE), (SIZE, SIZE), geo_end, contours=outline)))
        box, size = shared_box(masks)

        files = [out / f"a_{image}_seq.png", out / f"a_{image}_geo_2000.png",
                 out / f"a_{image}_geo_2000_zoom.png"] + \
            [out / f"a_{image}_zoom_{it}.png" for it in A_ITERS]
        seq_tiles = [render(box, size, states[it], set(red), outline) for it in A_SEQ]
        geo_tile = render(box, size, geo_end, set(red), outline)
        if not all_exist(files):
            save(strip(seq_tiles), files[0])
            save(geo_tile, files[1])
            save(render(zoom_box, zoom_size, geo_end, set(red), outline), files[2])
            for it in A_ITERS:
                save(render(zoom_box, zoom_size, states[it], set(red), outline),
                     out / f"a_{image}_zoom_{it}.png")
        sheet.append(seq_tiles + [geo_tile])

        same, dmax, dmean = compare_existing(snapshot(c3, 2000),
                                             EXISTING_C3 / c3.relative_to(RUNS / "C3_n16_s0")
                                             / "svg_logs/svg_iter2000.svg")
        same_final, fmax, _ = compare_existing(c3 / "final_svg.svg",
                                               EXISTING_C3 / c3.relative_to(RUNS / "C3_n16_s0")
                                               / "final_svg.svg")
        old_geo = Path(table[(image, "proposed")]["sketch"]).parent
        g_same, g_max, g_mean = compare_existing(snapshot(geo, 2000), old_geo / "svg_logs/svg_iter2000.svg")
        geo_check = {"existing_proposed_run": str(old_geo.relative_to(ROOT)),
                     "geo_iter2000_identical_to_existing": g_same,
                     "geo_iter2000_max_diff_px": g_max, "geo_iter2000_mean_diff_px": g_mean}
        # every part contour together (does the stroke sit on some other contour?)
        everything = {"*": [c for cs in contours.values() for c in cs]}
        by_id = {s["stroke"]: s for s in stats}
        rows.append({
            "image": image, "condition": "C3 (proposed init, geo loss off) / D0b (proposed)",
            "n": 16, "seed": 0, "red_strokes": " ".join(f"stroke_{i}" for i in red),
            "part": part,
            "dist_0_px": " ".join(f"{by_id[i]['dist_0']:.2f}" for i in red),
            "ret4_0": " ".join(f"{by_id[i]['ret4_0']:.2f}" for i in red),
            "dist_2000_px": " ".join(f"{by_id[i]['dist_2000']:.2f}" for i in red),
            "ret4_2000": " ".join(f"{by_id[i]['ret4_2000']:.2f}" for i in red),
            "moved_by_px": " ".join(f"{by_id[i]['dist_2000'] - by_id[i]['dist_0']:.2f}" for i in red),
            "geo_dist_2000_px": " ".join(
                f"{stroke_distances([geo_end[i]], [parts[i]], contours)[0][0]:.2f}" for i in red),
            "any_contour_dist_2000_px": " ".join(
                f"{stroke_distances([states[2000][i]], ['*'], everything)[0][0]:.2f}" for i in red),
            "geo_any_contour_dist_2000_px": " ".join(
                f"{stroke_distances([geo_end[i]], ['*'], everything)[0][0]:.2f}" for i in red),
            "zoom_box_512": " ".join(f"{v:.1f}" for v in zoom_box),
            "seq_box_512": " ".join(f"{v:.1f}" for v in box),
            "init_max_diff_C3_vs_D0b_px": round(init_diff, 6),
            "iter2000_identical_to_existing": same, "iter2000_max_diff_px": dmax,
            "iter2000_mean_diff_px": dmean, "final_identical_to_existing": same_final,
            "final_max_diff_px": fmax,
            **geo_check,
        })
        print(f"a {image}: red {red} ({part}) "
              f"{[round(by_id[i]['dist_0'], 1) for i in red]} -> "
              f"{[round(by_id[i]['dist_2000'], 1) for i in red]} px; "
              f"iter2000 identical={same} max diff {dmax}")
    if rows:
        keys = list(dict.fromkeys(k for r in sorted(rows, key=len, reverse=True) for k in r))
        write_csv(out / "a_summary.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    if sheet:
        save(contact(sheet), out / "contact_A.png")


def main(argv):
    what = argv[1] if len(argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if what in ("b", "all"):
        make_b()
    if what in ("c", "all"):
        make_c()
    if what in ("a", "all"):
        make_a(A_IMAGES)
        make_a(A_SPARES, OUT / "spares")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
