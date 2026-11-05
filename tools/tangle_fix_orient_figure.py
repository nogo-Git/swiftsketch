"""Check of the contour orientation of cov_orient / orient_init on real masks (before runs).

For a few teacher images: the legs instances (8-connected components of the SAM 3 legs
mask, optimization frame) and the outline (foreground mask moved into the optimization
frame) with arrows of the tangent t = (n_y, -n_x) every STEP contour points. The part
must lie on the LEFT of each arrow. Also prints, per layer, the fraction of contour
pixels whose left neighbour (3 px along (t_y, -t_x)) is inside the mask.

Usage: python tools/tangle_fix_orient_figure.py [sample ...]   (default lion_2355 dog_44)
Output: outputs/tangle_fix/orient_check/<sample>.png and check.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from losses.geo_loss_tangle import element_instances, inner_contour, left_tangent, outward_normal  # noqa: E402
from tangle_common import TEACHER, cache_dir_for, parse_svg, run_dir  # noqa: E402
from tangle_figures import opt_frame_image  # noqa: E402
from tangle_measure import fit_transform  # noqa: E402

OUT = ROOT / "outputs/tangle_fix/orient_check"
STEP = 14
COLORS = [(30, 90, 230), (20, 160, 60), (200, 60, 160), (230, 140, 0), (120, 60, 200)]


def masks_for(cls, sample):
    import glob
    z = np.load(glob.glob(str(cache_dir_for(cls, sample) / "masks_*.npz"))[0])
    names = [str(v) for v in z["names"]]
    npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
    rd = run_dir(cls, sample, 16)
    A, _, _ = fit_transform(parse_svg(open(rd / "svg_logs/svg_iter2000.svg").read()), parse_svg(str(npz["svg_16s"])))
    fg_img = Image.fromarray((npz["mask"] > 0).astype(np.uint8) * 255).resize((512, 512))
    fg = np.asarray(fg_img.transform(fg_img.size, Image.AFFINE,
                                     (A[0, 0], A[1, 0], A[2, 0], A[0, 1], A[1, 1], A[2, 1]),
                                     resample=Image.BILINEAR, fillcolor=0)) > 127
    img = opt_frame_image(Image.open(rd / "input.png").convert("RGB"), A)
    legs = (z[f"mask_{names.index('legs'):04d}"] > 0) & fg
    return img, fg, legs


def arrows(draw, mask, color):
    t = left_tangent(outward_normal(mask))
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        c = c.reshape(-1, 2)
        for x, y in c[::STEP]:
            v = t[y, x]
            x2, y2 = x + 11 * v[0], y + 11 * v[1]
            draw.line([(x, y), (x2, y2)], fill=color, width=2)
            # arrow head
            hx, hy = -v[0], -v[1]
            for s in (0.5, -0.5):
                c_, s_ = np.cos(s), np.sin(s)
                draw.line([(x2, y2), (x2 + 5 * (hx * c_ - hy * s_), y2 + 5 * (hx * s_ + hy * c_))], fill=color, width=2)


def left_inside(mask):
    t = left_tangent(outward_normal(mask))
    ys, xs = np.nonzero(inner_contour(mask))
    px = np.clip(np.rint(xs + 3 * t[ys, xs, 1]).astype(int), 0, mask.shape[1] - 1)
    py = np.clip(np.rint(ys - 3 * t[ys, xs, 0]).astype(int), 0, mask.shape[0] - 1)
    return float(mask[py, px].mean()), int(len(ys))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = sys.argv[1:] or ["lion_2355", "dog_44"]
    lines = []
    for s in samples:
        cls = s.split("_")[0]
        img, fg, legs = masks_for(cls, s)
        insts = element_instances({"legs": legs})
        base = Image.blend(img, Image.new("RGB", img.size, "white"), 0.6)
        legs_img, out_img = base.copy(), base.copy()
        d1, d2 = ImageDraw.Draw(legs_img), ImageDraw.Draw(out_img)
        for k, it in enumerate(insts):
            if it["comp"].sum() < 50:
                continue
            arrows(d1, it["comp"], COLORS[k % len(COLORS)])
            f, n = left_inside(it["comp"])
            lines.append(f"{s} legs#{k} contour px {n}: left side inside the instance {100 * f:.1f}%")
        arrows(d2, fg, (220, 20, 20))
        f, n = left_inside(fg)
        lines.append(f"{s} outline contour px {n}: left side inside the foreground {100 * f:.1f}%")
        sheet = Image.new("RGB", (1024, 540), "white")
        sheet.paste(legs_img, (0, 28))
        sheet.paste(out_img, (512, 28))
        ImageDraw.Draw(sheet).text((6, 6), f"{s}: legs instances (left) and outline (right); "
                                           "the part must be on the LEFT of each arrow", fill=(0, 0, 0))
        sheet.save(OUT / f"{s}.png")
    (OUT / "check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
