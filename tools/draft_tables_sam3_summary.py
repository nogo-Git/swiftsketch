"""Overlays and numbers from tools/draft_tables_sam3.py (no GPU).

Reads OUT/per_image/<class>/<sample>.json and the masks of the new cache
OUT/runs/_semantic_cache (the masks SAM3 kept after its area filters, in the
optimization frame, mapped to the original frame as in make_review_c2c3_figure.py).

  overlays/<class>/<class>_<element>.png  the 20 input images with that element's
                                          mask over them (1 element per figure)
  summary/detection.csv    per element: images with a detection above 0.3
                           (sam3_detected), images with a mask kept after the
                           area filters (sam3_present), mean best score
  summary/pairs.csv        per image, IoU of wings/wing_feathers, tail/tail_feathers
                           (bird) and tail/tail_tuft (lion), when both have a mask
  summary/coverage.csv     per image, share of the object mask (.npz mask) that
                           feathers (bird) / fur_markings (cat, dog) covers
  summary/allocation.csv   per image and n = 16, 24, 32: K (elements left after the
                           contour within 4 px of the outline is removed) and the
                           elements of K that get 0 strokes
  summary/summary.md       the per-element means of all of the above
"""

import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/draft_tables_sam3"
DRAFT = REPO / "configs/element_weights_draft"
PAIRS = {"bird": [("wings", "wing_feathers"), ("tail", "tail_feathers")], "lion": [("tail", "tail_tuft")]}
COVER = {"bird": ["feathers"], "cat": ["fur_markings"], "dog": ["fur_markings"]}
STROKES = ("16", "24", "32")
TILE = 192


def to_original(mask, frame):
    """make_review_c2c3_figure.to_original, with the frame recorded by the worker."""
    if "scale_w" not in frame:
        return mask > 0
    height, width = mask.shape
    yo, xo = np.mgrid[0:height, 0:width].astype(np.float64) + 0.5
    xr = (xo - frame["original_center_x"] * width) * frame["scale_w"] + width / 2
    yr = (yo - frame["original_center_y"] * height) * frame["scale_h"] + height / 2
    xi, yi = np.floor(xr).astype(int), np.floor(yr).astype(int)
    inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    out = np.zeros(mask.shape, dtype=bool)
    out[inside] = mask[yi[inside], xi[inside]] > 0
    return out


def load(record):
    data = np.load(record["target"], allow_pickle=True)
    image = Image.open(io.BytesIO(data["image"].item())).convert("RGB")
    fg = data["mask"] > 0
    path = OUT / "runs/_semantic_cache" / record["cache_hash"] / f"masks_{record['segmentation_key']}.npz"
    masks = {}
    with np.load(path) as archive:
        names = list(archive["names"])
        for i, name in enumerate(names):
            masks[str(name)] = to_original(archive[f"mask_{i:04d}"], record["frame"])
    if image.size != fg.shape[::-1]:
        image = image.resize(fg.shape[::-1])
    return image, fg, masks


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def tile(image, mask, label):
    base = np.asarray(image).astype(np.float32)
    if mask is not None:
        color = np.array([230, 30, 30], dtype=np.float32)
        base[mask] = 0.45 * base[mask] + 0.55 * color
    else:
        base = 0.5 * base + 0.5 * 255
    im = Image.fromarray(base.astype(np.uint8)).resize((TILE, TILE))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, TILE, 14], fill=(255, 255, 255))
    draw.text((3, 1), label, fill=(0, 0, 0))
    return im


def mean(values):
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else float("nan")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    records = defaultdict(list)
    for path in sorted((OUT / "per_image").glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[record["class"]].append(record)
    detection, pairs, coverage, allocation, md = [], [], [], [], []
    for cls, recs in records.items():
        recs.sort(key=lambda r: sorted(p.name for p in (Path(r["target"]).parent).glob("*.npz")).index(Path(r["target"]).name))
        table = json.loads((DRAFT / f"{cls}.json").read_text(encoding="utf-8"))["elements"]
        loaded = [load(r) for r in recs]
        tiles = defaultdict(list)
        for record, (image, fg, masks) in zip(recs, loaded):
            rows = {e["element_id"]: e for e in record["elements"]}
            for element in table:
                row = rows[element]
                tiles[element].append(tile(image, masks.get(element),
                                           f"{record['sample']} {row['sam3_score']:.2f}"
                                           + ("" if element in masks else " (none)")))
            for a, b in PAIRS.get(cls, []):
                both = a in masks and b in masks
                pairs.append({"class": cls, "image": record["sample"], "pair": f"{a}/{b}",
                              "a_present": a in masks, "b_present": b in masks,
                              "iou": f"{iou(masks[a], masks[b]):.4f}" if both else ""})
            for element in COVER.get(cls, []):
                share = float((masks[element] & fg).sum() / fg.sum()) if element in masks else 0.0
                coverage.append({"class": cls, "image": record["sample"], "element": element,
                                 "present": element in masks, "share_of_object": f"{share:.4f}"})
            for n in STROKES:
                a = record["allocation"][n]
                allocation.append({"class": cls, "image": record["sample"], "n": n, "K": a["K"],
                                   "zero_in_K": len(a["zero_in_K"]), "zero_elements": "|".join(a["zero_in_K"]),
                                   "retained": len(a["retained"]),
                                   "not_in_K": "|".join(e for e in a["retained"] if e not in a["after_outline_4px"]),
                                   "duplicates": "|".join(d["removed"] for d in a["duplicates_removed"]),
                                   "gpu": f"{record['gpu']['host']}/{record['gpu']['model']}",
                                   "seconds": record["seconds"]})
        for element, entry in table.items():
            rows = [next(e for e in r["elements"] if e["element_id"] == element) for r in recs]
            detection.append({"class": cls, "element": element, "category": entry["category"],
                              "include_draft": entry["include"], "images": len(rows),
                              "detected_0.3": sum(r["sam3_detected"] for r in rows),
                              "mask_kept": sum(r["sam3_present"] for r in rows),
                              "mean_score": f"{mean([r['sam3_score'] for r in rows]):.3f}",
                              "rejected_examples": "|".join(sorted({str(x) for r in rows for x in r["rejected"]})[:3])})
            cols = 5
            grid = Image.new("RGB", (cols * TILE, ((len(tiles[element]) + cols - 1) // cols) * TILE + 20), "white")
            ImageDraw.Draw(grid).text((4, 4), f"{cls} / {element} ({rows[0]['noun_phrase']!r}), "
                                              f"include={entry['include']}, red = SAM3 mask kept", fill=(0, 0, 0))
            for i, im in enumerate(tiles[element]):
                grid.paste(im, ((i % cols) * TILE, 20 + (i // cols) * TILE))
            out = OUT / "overlays" / cls / f"{cls}_{element}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            grid.save(out)
    summary = OUT / "summary"
    write_csv(summary / "detection.csv", detection)
    write_csv(summary / "pairs.csv", pairs)
    write_csv(summary / "coverage.csv", coverage)
    write_csv(summary / "allocation.csv", allocation)

    md += ["# 下書きの表の SAM3（学習画像、各クラスの最初の 20 枚）", "",
           "## 要素ごとの検出", "",
           "| class | element | category | include（下書き） | score > 0.3 | マスクが残った | 平均 score |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {d['class']} | {d['element']} | {d['category']} | {d['include_draft']} | {d['detected_0.3']}/{d['images']} "
           f"| {d['mask_kept']}/{d['images']} | {d['mean_score']} |" for d in detection]
    md += ["", "## 重なりそうな組の IoU（両方にマスクがある画像の平均）", "",
           "| class | pair | 両方あり | 平均 IoU | IoU ≥ 0.9（重複として除かれる） |", "|---|---|---|---|---|"]
    for (cls, pair), rows in sorted(_group(pairs, ("class", "pair")).items()):
        values = [float(r["iou"]) for r in rows if r["iou"]]
        md.append(f"| {cls} | {pair} | {len(values)}/{len(rows)} | {mean(values):.3f} | {sum(v >= 0.9 for v in values)} |")
    md += ["", "## 物体のマスクを覆う割合", "",
           "| class | element | マスクあり | 平均（マスクありの画像） | 平均（なしを 0） |", "|---|---|---|---|---|"]
    for (cls, element), rows in sorted(_group(coverage, ("class", "element")).items()):
        present = [float(r["share_of_object"]) for r in rows if r["present"]]
        md.append(f"| {cls} | {element} | {len(present)}/{len(rows)} | {mean(present):.3f} "
                  f"| {mean([float(r['share_of_object']) for r in rows]):.3f} |")
    md += ["", "## 配分（外形から 4 px 以内を除いた後の要素数 K と、K のうち 0 本の要素数、画像の平均）", "",
           "| class | n | K の平均（最小〜最大） | 0 本の平均 | 0 本が 1 つ以上の画像 |", "|---|---|---|---|---|"]
    for (cls, n), rows in sorted(_group(allocation, ("class", "n")).items(), key=lambda x: (x[0][0], int(x[0][1]))):
        ks = [r["K"] for r in rows]
        zeros = [r["zero_in_K"] for r in rows]
        md.append(f"| {cls} | {n} | {mean(ks):.2f}（{min(ks)}〜{max(ks)}） | {mean(zeros):.2f} | {sum(z > 0 for z in zeros)}/{len(rows)} |")
    (summary / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def _group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


if __name__ == "__main__":
    main()
