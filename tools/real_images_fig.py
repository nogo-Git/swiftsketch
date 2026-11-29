"""Comparison figure of the real-photo evaluation (outputs/real_images/plan.md §5): per class 2 images, columns
input (the masked 512 input of the run) / SAM 3 element masks (V2_n16_s0 run's masks mapped back to the 512 input
frame, as tools/summarize_main_v2.py Reference, filled in colours with the element names) / CS (KM) / V2, seed 0.
The images are drawn before looking at the sketches: random.Random(f"real-figure-{cls}").sample(images of the class, 2).

    python tools/real_images_fig.py [N ...]   -> outputs/real_images/report_figs/fig_n<N>.png (default 16 32)
    python tools/real_images_fig.py misses    -> report_figs/fig_sam3_misses.png: the 4 images with the most SAM 3
                                                 dropped parts in their V2_n16_s0 run (ties: file order), n 16
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/real_images"
sys.path.insert(0, str(REPO / "tools"))
import summarize_main_v2 as smv  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
          (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40), (128, 0, 0)]
S = 256


def picks():
    rows = [line.split() for line in (OUT / "list_all.txt").read_text().splitlines() if line.strip()]
    by = {}
    for cls, name in rows:
        by.setdefault(cls, []).append(Path(name).stem)
    return [(c, s) for c in sorted(by) for s in random.Random(f"real-figure-{c}").sample(sorted(by[c]), 2)]


def mask_panel(cls, sample):
    run = smv.run_dir(OUT / "runs/V2_n16_s0", cls, sample)
    meta = json.loads((run / "meta.json").read_text())
    config = np.load(run / "config.npy", allow_pickle=True).item()
    masks = np.load(OUT / "runs/_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz")
    names = list(masks["names"])
    base = np.asarray(Image.open(run / "input.png").convert("RGB")).astype(float) * 0.45 + 255 * 0.55
    labels = []
    for i, part in enumerate(p for p in meta["effective_parts"] if p["name"] != "outline"):
        if part["name"] not in names:
            labels.append((part["name"] + " (no mask)", (120, 120, 120)))
            continue
        m = smv.to_original(masks[f"mask_{names.index(part['name']):04d}"], config)
        col = COLORS[i % len(COLORS)]
        base[m] = base[m] * 0.35 + np.array(col) * 0.65
        labels.append((part["name"], col))
    for d in meta.get("sam_dropped_parts", []):
        labels.append((d + " (dropped)", (120, 120, 120)))
    im = Image.fromarray(base.clip(0, 255).astype(np.uint8)).resize((S, S))
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    for j, (t, col) in enumerate(labels[:14]):
        dr.text((3, 2 + 11 * j), t, fill=col, font=font)
    return im


def sketch(method, n, cls, sample):
    run = smv.run_dir(OUT / f"runs/{method}_n{n}_s0", cls, sample)
    return Image.open(run / "final_sketch.png").convert("RGB").resize((S, S))


def misses():
    rows = [line.split() for line in (OUT / "list_all.txt").read_text().splitlines() if line.strip()]
    scored = []
    for k, (cls, name) in enumerate(rows):
        meta = json.loads((smv.run_dir(OUT / "runs/V2_n16_s0", cls, Path(name).stem) / "meta.json").read_text())
        scored.append((-len(meta.get("sam_dropped_parts", [])), k, cls, Path(name).stem))
    return [(c, s) for _, _, c, s in sorted(scored)[:4]]


def main(ns, items=None, stem="fig_n{n}"):
    font = ImageFont.load_default()
    out = OUT / "report_figs"
    out.mkdir(exist_ok=True)
    items = items or picks()
    for n in ns:
        head = 16
        fig = Image.new("RGB", (S * 4 + 110, head + S * len(items)), "white")
        dr = ImageDraw.Draw(fig)
        for k, t in enumerate(["input", "SAM 3 masks (V2)", f"CS n{n}", f"V2 n{n}"]):
            dr.text((110 + S * k + 4, 2), t, fill="black", font=font)
        for r, (cls, sample) in enumerate(items):
            y = head + S * r
            run = smv.run_dir(OUT / "runs/V2_n16_s0", cls, sample)
            panels = [Image.open(run / "input.png").convert("RGB").resize((S, S)), mask_panel(cls, sample),
                      sketch("KM", n, cls, sample), sketch("V2", n, cls, sample)]
            for k, p in enumerate(panels):
                fig.paste(p, (110 + S * k, y))
            dr.text((4, y + S // 2), sample, fill="black", font=font)
        path = out / (stem.format(n=n) + ".png")
        fig.save(path)
        print(path, fig.size)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["misses"]:
        sys.exit(main([16], misses(), "fig_sam3_misses"))
    sys.exit(main([int(a) for a in sys.argv[1:]] or [16, 32]))
