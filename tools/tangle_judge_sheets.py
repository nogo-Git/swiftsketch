"""Sheets for a human check of metric (a) (revision 2, d = 6): 40 random straddling strokes
of the V2 teacher and 40 of the ControlSketch teacher (pooled over the 6 classes and
n = 16, 24, 32; every straddling stroke equally likely; numpy seed 20261104).

Each item: input image (optimization frame) | contours (the straddled instances in blue
and green, the others grey) with the stroke in red | the whole sketch over the faint
image with the stroke in red.
Outputs in outputs/tangle_check/judge/: <method>_page<k>.png (10 items per page) and
judge.csv (id, method, class, n, sample, stroke, instances, judgement = blank).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tangle_common import CS_TRAIN, TEACHER, cache_dir_for, load_instances, parse_svg, run_dir, sample_bezier  # noqa: E402
from tangle_figures import opt_frame_image  # noqa: E402
from tangle_measure import apply_inverse, fit_transform  # noqa: E402

ROOT = TEACHER.parent.parent
MEAS = ROOT / "outputs/tangle_check/measure_r2"
OUT = ROOT / "outputs/tangle_check/judge"
T = 300
K = 40
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
except OSError:
    FONT = ImageFont.load_default()


def pool(method):
    items = []
    for n in (16, 24, 32):
        for line in open(MEAS / f"{method}_n{n}.jsonl"):
            r = json.loads(line)
            for s, det in r["d6"]["straddle_detail"].items():
                items.append((r["cls"], r["sample"], n, int(s), det))
    return items


def strokes_for(method, cls, sample, n, npz):
    rd16 = run_dir(cls, sample, 16)
    A, _, _ = fit_transform(parse_svg(open(rd16 / "svg_logs/svg_iter2000.svg").read()),
                            parse_svg(str(npz["svg_16s"])))
    if method == "v2":
        cp = parse_svg(open(run_dir(cls, sample, n) / "svg_logs/svg_iter2000.svg").read())
    else:
        key = parse_svg(str(np.load(CS_TRAIN / f"{cls}/{sample}.npz")[f"svg_{n}s"]))
        cp = apply_inverse(A, key).reshape(key.shape)
    return cp, A


def item_image(idx, method, cls, sample, n, k, det):
    npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
    insts = load_instances(cache_dir_for(cls, sample), npz["mask"])
    cp, A = strokes_for(method, cls, sample, n, npz)
    img = opt_frame_image(Image.open(run_dir(cls, sample, 16) / "input.png").convert("RGB"), A)
    straddled = {(el, ix) for el, ixs in det for ix in ixs}
    cont = np.full((512, 512, 3), 255, np.uint8)
    hi = [(30, 90, 230), (20, 160, 60), (150, 60, 200), (230, 150, 0)]
    for it in insts:
        c = ndimage.binary_dilation(it["contour"])
        cont[c] = (190, 190, 190)
    j = 0
    for it in insts:
        if (it["element"], it["idx"]) in straddled:
            cont[ndimage.binary_dilation(it["contour"], iterations=2)] = hi[j % len(hi)]
            j += 1
    pts = sample_bezier(cp, 64)
    p2 = Image.fromarray(cont)
    d2 = ImageDraw.Draw(p2)
    d2.line([tuple(p) for p in pts[k]], fill=(220, 20, 20), width=5)
    p3 = Image.blend(img, Image.new("RGB", img.size, "white"), 0.6)
    d3 = ImageDraw.Draw(p3)
    for s in range(len(cp)):
        if s != k:
            d3.line([tuple(p) for p in pts[s]], fill=(0, 0, 0), width=2)
    d3.line([tuple(p) for p in pts[k]], fill=(220, 20, 20), width=5)
    row = Image.new("RGB", (3 * T, T + 22), "white")
    for i, im in enumerate((img, p2, p3)):
        row.paste(im.resize((T, T)), (i * T, 22))
    label = "; ".join(f"{el}#{'/'.join(map(str, ixs))}" for el, ixs in det)
    ImageDraw.Draw(row).text((4, 3), f"#{idx}  {cls} {sample} n={n} stroke {k}  [{label}]",
                             fill=(0, 0, 0), font=FONT)
    return row, label


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261104)
    rows = []
    for method in ("v2", "cs"):
        items = pool(method)
        pick = rng.choice(len(items), size=K, replace=False)
        imgs = []
        for j, i in enumerate(pick, 1):
            cls, sample, n, k, det = items[i]
            idx = f"{method}-{j:02d}"
            im, label = item_image(idx, method, cls, sample, n, k, det)
            imgs.append(im)
            rows.append(dict(id=idx, method=method, cls=cls, n=n, sample=sample, stroke=k,
                             instances=label, judgement="", note=""))
        for p in range(0, K, 10):
            page = Image.new("RGB", (3 * T, (T + 22) * 10), "white")
            for r, im in enumerate(imgs[p:p + 10]):
                page.paste(im, (0, r * (T + 22)))
            page.save(OUT / f"{method}_page{p // 10 + 1}.png")
        print(method, len(items), "straddling strokes in the pool")
    with open(OUT / "judge.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
