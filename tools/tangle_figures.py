"""Contact sheets for the tangling check: per class, the top-K images by (a) straddle.

Each row: optimization input | instance contours (colour per instance, legend) |
sketch (strokes flagged by the metric in red) over faint contours.
For V2 a fourth panel shows the init (iter 0) with the strokes flagged as moved
(b, other instance: blue; other element: orange).

Usage: python tools/tangle_figures.py --method v2 --n 16 [--d 6] [--k 8] [--key straddle]
       [--measure DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tangle_common import (CS_TRAIN, PALETTE, TEACHER, cache_dir_for, draw_contours,  # noqa: E402
                           load_instances, parse_svg, run_dir, sample_bezier)
from tangle_measure import apply_inverse, fit_transform  # noqa: E402

ROOT = TEACHER.parent.parent
CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]
T = 256  # tile size

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except OSError:
    FONT = ImageFont.load_default()


def strokes_img(cp, colors, base, width=2):
    img = base.copy()
    dr = ImageDraw.Draw(img)
    pts = sample_bezier(cp, 64)
    order = sorted(range(len(cp)), key=lambda s: colors[s] != (0, 0, 0))
    for s in order:
        dr.line([tuple(p) for p in pts[s]], fill=colors[s], width=width + (1 if colors[s] != (0, 0, 0) else 0))
    return img


def opt_frame_image(img, A):
    """Image in the npz frame -> optimization frame (img = opt * M + t)."""
    return img.transform(img.size, Image.AFFINE,
                         (A[0, 0], A[1, 0], A[2, 0], A[0, 1], A[1, 1], A[2, 1]),
                         resample=Image.BILINEAR, fillcolor=(255, 255, 255))


def faint(img, a=0.7):
    return Image.blend(img, Image.new("RGB", img.size, "white"), a)


def row_for(cls, sample, method, n, rec, d):
    npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
    insts = load_instances(cache_dir_for(cls, sample), npz["mask"])
    rd = run_dir(cls, sample, n)
    rd16 = run_dir(cls, sample, 16)
    A, _, _ = fit_transform(parse_svg(open(rd16 / "svg_logs/svg_iter2000.svg").read()),
                            parse_svg(str(npz["svg_16s"])))
    oi = opt_frame_image(Image.open(rd / "input.png").convert("RGB"), A)
    cont = draw_contours(insts)
    leg = ImageDraw.Draw(cont)
    for k, it in enumerate(insts):
        leg.text((4, 4 + 12 * k), f"{it['element']}#{it['idx']}", fill=PALETTE[k % len(PALETTE)], font=FONT)
    if method == "v2":
        fin = parse_svg(open(rd / "svg_logs/svg_iter2000.svg").read())
        init = parse_svg(open(rd / "svg_logs/svg_iter0.svg").read())
    else:
        key = parse_svg(str(np.load(CS_TRAIN / f"{cls}/{sample}.npz")[f"svg_{n}s"]))
        fin, init = apply_inverse(A, key).reshape(key.shape), None
    r = rec[f"d{d}"]
    red = set(r["straddle_ids"])
    col = [(220, 20, 20) if s in red else (0, 0, 0) for s in range(len(fin))]
    tiles = [oi, cont, strokes_img(fin, col, faint(cont, 0.6))]
    if init is not None:
        mi = r["move_ids"]
        c0 = []
        for s in range(len(init)):
            c0.append((30, 90, 230) if s in mi["other_instance"] else
                      (240, 140, 0) if s in mi["other_element"] else (0, 0, 0))
        tiles.append(strokes_img(init, c0, faint(cont, 0.6)))
        c1 = [(30, 90, 230) if s in mi["other_instance"] else (240, 140, 0) if s in mi["other_element"]
              else (0, 0, 0) for s in range(len(fin))]
        tiles.append(strokes_img(fin, c1, faint(cont, 0.6)))
    tiles = [t.resize((T, T)) for t in tiles]
    row = Image.new("RGB", (T * len(tiles), T + 16), "white")
    for i, t in enumerate(tiles):
        row.paste(t, (T * i, 16))
    detail = "; ".join(f"s{s}:{'/'.join(e + str(ix) for e, ix in v)}" for s, v in list(r["straddle_detail"].items())[:4])
    ImageDraw.Draw(row).text((4, 2), f"{sample} n={n} (a)={r['straddle']}/{rec['n_strokes']}  {detail}",
                             fill=(0, 0, 0), font=FONT)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="v2")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--key", default="straddle")
    ap.add_argument("--measure", default=str(ROOT / "outputs/tangle_check/measure"))
    ap.add_argument("--out", default=str(ROOT / "outputs/tangle_check/figures"))
    ap.add_argument("--classes", default=",".join(CLASSES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = {}
    for line in open(Path(args.measure) / f"{args.method}_n{args.n}.jsonl"):
        r = json.loads(line)
        recs[(r["cls"], r["sample"])] = r
    for cls in args.classes.split(","):
        rows = [r for (c, _), r in recs.items() if c == cls]
        if args.key == "straddle":
            score = lambda r: (r[f"d{args.d}"]["straddle"], r[f"d{args.d}"]["straddle"] / r["n_strokes"])  # noqa: E731
        else:
            score = lambda r: (len(r[f"d{args.d}"]["move_ids"][args.key]),)  # noqa: E731
        rows.sort(key=lambda r: (score(r), r["sample"]), reverse=True)
        sel = rows[:args.k]
        imgs = [row_for(cls, r["sample"], args.method, args.n, r, args.d) for r in sel]
        sheet = Image.new("RGB", (imgs[0].width, sum(i.height for i in imgs)), "white")
        y = 0
        for im in imgs:
            sheet.paste(im, (0, y))
            y += im.height
        p = out / f"{args.method}_n{args.n}_d{args.d}_{args.key}_{cls}.png"
        sheet.save(p)
        with open(out / f"{args.method}_n{args.n}_d{args.d}_{args.key}_{cls}.txt", "w") as f:
            for r in sel:
                f.write(f"{r['sample']} {score(r)}\n")
        print(p)


if __name__ == "__main__":
    main()
