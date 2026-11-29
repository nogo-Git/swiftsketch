"""Real-photo evaluation of V2 and ControlSketch (outputs/real_images/plan.md).

    select      COCO 2017 val -> outputs/real_images/candidates.json and selection (rule of plan.md §1, decided
                before looking at any image); writes candidates.csv
    download    the chosen images (coco_url) -> outputs/real_images/coco/images/, sources.csv (license, flickr_url)
    prep        GPU: square crop, RMBG-1.4 mask, BLIP-2 caption, DDIM-inversion attention -> data/<class>/<id>.npz
                (the layout of SDXL_samples/*.npz, written like make_sdxl_data.save_compressed_npz)
    attncheck   GPU: DDIM-inversion attention on 10 evaluation images vs their stored (generation-time) attention

Usage (from the repo root): python tools/real_images.py select | download | prep | attncheck
"""

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/real_images"
ANN = OUT / "coco/annotations/instances_val2017.json"
# val2017 alone gives 0-1 images per class under the rule (11-29); train2017 (same licenses, same annotations
# release) fills the rest: the val candidates come first, then the train candidates (each in its random order)
ANNS = (("val2017", ANN), ("train2017", OUT / "coco/annotations/instances_train2017.json"))
CLASSES_MAIN = ("airplane", "bicycle", "elephant", "horse")
CLASSES_EXTRA = ("cat", "dog", "bird")
LICENSES = (4,)            # CC BY 2.0 (plan §1-1); 7 / 8 only if a class runs short (recorded)
LICENSES_MORE = (7, 8)
MIN_AREA = 0.15            # mask area / image area
BORDER = 0.02              # bbox at least 2 % of the side away from every border
OCCLUDE = 0.30             # other instances may cover at most 30 % of the target bbox
SIDE_RATIO, SIDE_RATIO_MAX = 0.87, None   # long bbox side / crop side (median of the 50 SDXL evaluation images)
TAKE, NEED = None, 5     # 11-29 16:55: all candidates in order (21 of 43 failed the single-object check of the RMBG mask)
# relaxation levels, used in turn only for a class still short of NEED after the previous level (11-29 16:55)
LEVELS = ((0.15, 0.02), (0.10, 0.02), (0.10, 0.01))
SEED = "real-images-20261129"


def crop_box(bbox, w, h):
    """Square crop around bbox (x, y, bw, bh): side = long side / 0.87, shifted to stay inside the image; when the
    square is larger than the image (wide airplanes, bicycles), the part outside is padded with white (11-29: the
    input is masked to a white background before the optimization and SAM 3 anyway). Returns [x0, y0, side, pad]."""
    x, y, bw, bh = bbox
    side = max(bw, bh) / SIDE_RATIO
    cx, cy = x + bw / 2, y + bh / 2
    x0 = min(max(cx - side / 2, 0), w - side) if side <= w else cx - side / 2
    y0 = min(max(cy - side / 2, 0), h - side) if side <= h else cy - side / 2
    pad = side > w or side > h
    return [float(x0), float(y0), float(side), bool(pad)]


def bbox_cover(a, b):
    """share of bbox a covered by bbox b"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3])


def select():
    result, rows = {}, []
    per_split = {}
    for split, path in ANNS:
        per_split[split] = candidates(json.loads(path.read_text()), split)
    for cls in CLASSES_MAIN + CLASSES_EXTRA:
        order, seen, counts = [], set(), {}
        for level, (min_area, border) in enumerate(LEVELS):
            for split, _ in ANNS:
                cand = sorted((c for c in per_split[split][cls]
                               if c["license_id"] in LICENSES + LICENSES_MORE and c["image_id"] not in seen
                               and c["area_ratio"] >= min_area and c["border"] >= border),
                              key=lambda c: c["image_id"])
                if level == 0:
                    # the order of the first selection (16:20): CC BY 2.0 shuffled with the same seed, then 7 / 8
                    by4 = [c for c in cand if c["license_id"] in LICENSES]
                    more = [c for c in cand if c["license_id"] not in LICENSES]
                    shuffled = (random.Random(f"{SEED}-{cls}-{split}").sample(by4, len(by4))
                                + random.Random(f"{SEED}-{cls}-{split}-lic78").sample(more, len(more)))
                else:
                    rnd = random.Random(f"{SEED}-{cls}-{split}-level{level}")
                    shuffled = rnd.sample(cand, len(cand))
                for c in shuffled:
                    c["level"] = level
                    seen.add(c["image_id"])
                order += shuffled
                counts[f"{split}_level{level}"] = len(shuffled)
        note = "levels " + str(LEVELS)
        result[cls] = {"licenses": note, "n_candidates": counts, "order": order}
        print(f"{cls}: candidates {counts} ({note}), take {len(order)} ({[c['split'] for c in order]})")
        rows += [{"class": cls, "rank": i, **{k: v for k, v in c.items() if k not in ("bbox", "crop")}}
                 for i, c in enumerate(order)]
    rule = {"seed": SEED, "min_area": MIN_AREA, "border": BORDER, "occlude": OCCLUDE, "side_ratio": SIDE_RATIO,
            "side_ratio_max": SIDE_RATIO_MAX, "take": TAKE, "need": NEED,
            "licenses": "CC BY 2.0 (id 4); 7/8 added only for a class with fewer than TAKE candidates",
            "splits": "val2017 candidates first, then train2017 (each shuffled with its own seed)"}
    (OUT / "candidates.json").write_text(json.dumps({"rule": rule, "classes": result}, indent=1))
    with (OUT / "candidates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


def candidates(d, split):
    """{class: [candidate]} under the rule (every license; the license is filtered in select)"""
    cats = {c["name"]: c["id"] for c in d["categories"]}
    images = {im["id"]: im for im in d["images"]}
    by_image = {}
    for a in d["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    lic = {x["id"]: x for x in d["licenses"]}
    out = {}
    for cls in CLASSES_MAIN + CLASSES_EXTRA:
        cid = cats[cls]
        if True:
            cand = []
            for iid, anns in by_image.items():
                im = images[iid]
                mine = [a for a in anns if a["category_id"] == cid]
                if len(mine) != 1 or mine[0]["iscrowd"]:
                    continue
                a = mine[0]
                w, h = im["width"], im["height"]
                if a["area"] / (w * h) < min(l[0] for l in LEVELS):
                    continue
                x, y, bw, bh = a["bbox"]
                border = min(x, y, w - x - bw, h - y - bh) / max(w, h)
                if border < min(l[1] for l in LEVELS):
                    continue
                if any(bbox_cover(a["bbox"], o["bbox"]) > OCCLUDE for o in anns if o is not a):
                    continue
                box = crop_box(a["bbox"], w, h)
                cand.append({"split": split, "image_id": iid, "ann_id": a["id"], "file_name": im["file_name"],
                             "coco_url": im["coco_url"], "flickr_url": im.get("flickr_url", ""),
                             "license_id": im["license"], "license": lic[im["license"]]["name"],
                             "license_url": lic[im["license"]]["url"], "width": w, "height": h,
                             "area_ratio": a["area"] / (w * h), "border": border, "bbox": a["bbox"], "crop": box[:3],
                             "pad": box[3]})
        out[cls] = cand
    return out


def download():
    import urllib.request

    sel = json.loads((OUT / "candidates.json").read_text())["classes"]
    dest = OUT / "coco/images"
    dest.mkdir(parents=True, exist_ok=True)
    for cls, v in sel.items():
        for c in v["order"]:
            p = dest / c["file_name"]
            if not p.exists():
                req = urllib.request.Request(c["coco_url"], headers={"User-Agent": "research-script"})
                p.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    rows = [{"class": cls, "rank": i, "image_id": c["image_id"], "file_name": c["file_name"],
             "coco_url": c["coco_url"], "flickr_url": c["flickr_url"], "license": c["license"],
             "license_url": c["license_url"]}
            for cls, v in sel.items() for i, c in enumerate(v["order"])]
    with (OUT / "sources.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images in {dest}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit({"select": select, "download": download}[cmd]())
