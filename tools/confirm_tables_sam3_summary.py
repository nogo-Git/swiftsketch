"""Numbers, overlays and exclusion proposals from tools/confirm_tables_sam3.py (no GPU).

Reads OUT/per_image/<class>/<sample>.json and the masks of OUT/runs/_semantic_cache
(mapped to the original frame as in draft_tables_sam3_summary.py), and the object
mask of each image's npz.

  per element  images with a detection above 0.3, images with a mask kept after the
               area filters, images whose mask the max_part_area_ratio filter
               removed (the mask was nearly the whole object), mean best score,
               share of the object mask covered (mean over images with a mask)
  pairs        every pair of elements with masks in the same image: IoU, images
               with IoU >= 0.9, share of the smaller mask inside the larger

Proposals (decision rules of 10/27):
  principle 1  a pair whose IoU is >= 0.9 in a majority of the images where both
               have a mask: the finer element is removed (FINER, else the one with
               the smaller mean mask). Containment (a small part inside a larger
               one at low IoU) is not a reason.
  principle 2  a texture (category pattern), or an element that is not a region and
               whose mask is nearly the whole object (mean cover >= 0.5, or removed
               by the area filter in a majority of its detections)
  principle 3  category convention or context (include false in every table)

overlays/<class>/<class>_<element>.jpg  the 20 images with the element's mask in
red, 1 element per image (JPEG, under 2 MB). The five elements removed after the
workshop by looking at the evaluation images (configs/mask_verification.json,
unreliable) and the fifteen of configs/element_weights_draft/
mask_verification_todo.json get a coloured banner and their own list in summary.md.

Writes OUT/summary/{elements,pairs,proposals}.csv and summary.md.
"""

import csv
import io
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO / "tools"))
from confirm_tables_sam3 import CLASSES, OUT, PER_CLASS, source_table  # noqa: E402
from draft_tables_sam3_summary import TILE, tile, to_original  # noqa: E402

MAX_BYTES = 2 * 1024 * 1024
# The finer element of a pair (principle 1), when the name says which one it is.
FINER = {
    ("airplane", "tail", "vertical_stabilizer"): "vertical_stabilizer",
    ("airplane", "tail", "horizontal_stabilizers"): "horizontal_stabilizers",
    ("airplane", "vertical_stabilizer", "horizontal_stabilizers"): "horizontal_stabilizers",
    ("bicycle", "seat", "saddle"): "saddle",
    ("flower", "center", "stamen"): "stamen",
    ("flower", "leaf", "sepal"): "sepal",
    ("guitar", "neck", "fretboard"): "fretboard",
    ("bird", "wings", "wing_feathers"): "wing_feathers",
    ("bird", "tail", "tail_feathers"): "tail_feathers",
    ("lion", "tail", "tail_tuft"): "tail_tuft",
    ("cat", "paws", "claws"): "claws",
    ("lion", "paws", "claws"): "claws",
}
# The proposal made from the evaluation images (and, for the four new classes, from
# the same training images with the earlier rule), for the comparison.
PREVIOUS = {
    "bird": {"wing_feathers": "1", "tail_feathers": "1", "feathers": "2"},
    "cat": {"claws": "1", "fur_markings": "2"},
    "dog": {"fur_markings": "2"},
    "lion": {"tail_tuft": "1", "claws": "1"},
    "elephant": {"wrinkles": "2"},
    "fish": {"scales": "2", "markings": "2"},
    "airplane": {"vertical_stabilizer": "1", "horizontal_stabilizers": "1"},
    "bicycle": {"saddle": "1"},
    "flower": {"stamen": "1", "sepal": "1"},
    "guitar": {"fretboard": "1"},
    "teapot": {"decorative_pattern": "2"},
}
LINEAR = ("whiskers",)


def marked():
    verification = json.loads((REPO / "configs/mask_verification.json").read_text(encoding="utf-8"))["elements"]
    todo = json.loads((REPO / "configs/element_weights_draft/mask_verification_todo.json").read_text(encoding="utf-8"))["elements"]
    out = {k: "研究会で除外（評価画像で unreliable）" for k, v in verification.items() if v.get("status") == "unreliable"}
    out.update({k: "mask_verification_todo" for k in todo})
    return out


def load(record):
    data = np.load(record["target"], allow_pickle=True)
    image = Image.open(io.BytesIO(data["image"].item())).convert("RGB")
    fg = data["mask"] > 0
    path = OUT / "runs/_semantic_cache" / record["cache_hash"] / f"masks_{record['segmentation_key']}.npz"
    masks = {}
    with np.load(path) as archive:
        for i, name in enumerate(archive["names"]):
            masks[str(name)] = to_original(archive[f"mask_{i:04d}"], record["frame"])
    if image.size != fg.shape[::-1]:
        image = image.resize(fg.shape[::-1])
    return image, fg, masks


def save_grid(tiles, title, banner, path):
    cols = 5
    head = 20 + (18 if banner else 0)
    grid = Image.new("RGB", (cols * TILE, ((len(tiles) + cols - 1) // cols) * TILE + head), "white")
    draw = ImageDraw.Draw(grid)
    draw.text((4, 4), title, fill=(0, 0, 0))
    if banner:
        draw.rectangle([0, 20, cols * TILE, 37], fill=(255, 200, 0))
        draw.text((4, 22), banner, fill=(0, 0, 0))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % cols) * TILE, head + (i // cols) * TILE))
    path.parent.mkdir(parents=True, exist_ok=True)
    for quality in (90, 80, 70, 60):
        grid.save(path, quality=quality)
        if path.stat().st_size <= MAX_BYTES:
            return
    raise RuntimeError(f"{path} over 2 MB")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    special = marked()
    element_rows, pair_rows, proposals = [], [], []
    md = ["# クラスの表の見直し：確認用の画像での SAM 3（14 クラス × 20 枚、評価画像は使わない）", ""]
    per_class_md = []
    for cls in CLASSES:
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "per_image" / cls).glob("*.json"))]
        recs.sort(key=lambda r: Path(r["target"]).name)
        table = json.loads(source_table(cls).read_text(encoding="utf-8"))["elements"]
        loaded = [load(r) for r in recs]
        stats = {e: defaultdict(list) for e in table}
        pairs = defaultdict(list)
        tiles = defaultdict(list)
        for record, (image, fg, masks) in zip(recs, loaded):
            rows = {e["element_id"]: e for e in record["elements"]}
            for element in table:
                row = rows.get(element)
                s = stats[element]
                if row is None:
                    s["not_segmented"].append(record["sample"])
                    tiles[element].append(tile(image, None, f"{record['sample']} (not segmented)"))
                    continue
                s["detected"].append(bool(row["sam3_detected"]))
                s["score"].append(float(row["sam3_score"] or 0.0))
                s["area_rejected"].append(any(x.get("reason") == "max_part_area_ratio" for x in row["rejected"] or []))
                if element in masks:
                    s["cover"].append(float((masks[element] & fg).sum() / fg.sum()))
                    s["area"].append(float(masks[element].sum()))
                tiles[element].append(tile(image, masks.get(element), f"{record['sample']} {row['sam3_score'] or 0:.2f}"
                                           + ("" if element in masks else " (none)")))
            order = [e for e in table if e in masks]
            for a, b in itertools.combinations(order, 2):
                inter = float((masks[a] & masks[b]).sum())
                union = float((masks[a] | masks[b]).sum())
                small = float(min(masks[a].sum(), masks[b].sum()))
                pairs[(a, b)].append((inter / union if union else 0.0, inter / small if small else 0.0))
        n = len(recs)
        for element, entry in table.items():
            s = stats[element]
            key = f"{cls}/{element}"
            row = {"class": cls, "element": element, "category": entry["category"], "include": entry["include"],
                   "images": n, "detected_0.3": sum(s["detected"]), "mask_kept": len(s["cover"]),
                   "area_rejected": sum(s["area_rejected"]), "not_segmented": len(s["not_segmented"]),
                   "mean_score": round(float(np.mean(s["score"])), 3) if s["score"] else "",
                   "cover_mean": round(float(np.mean(s["cover"])), 3) if s["cover"] else "",
                   "cover_max": round(max(s["cover"]), 3) if s["cover"] else "",
                   "marked": special.get(key, "")}
            element_rows.append(row)
            save_grid(tiles[element], f"{cls} / {element} ({entry['category']}), include={entry['include']}, "
                      f"red = SAM3 mask kept, score > 0.3 in {row['detected_0.3']}/{n}",
                      special.get(key, ""), OUT / "overlays" / cls / f"{cls}_{element}.jpg")
        area = {e: float(np.mean(stats[e]["area"])) if stats[e]["area"] else 0.0 for e in table}
        for (a, b), values in pairs.items():
            ious = [v[0] for v in values]
            ge = sum(v >= 0.9 for v in ious)
            row = {"class": cls, "a": a, "b": b, "images_both": len(values), "iou_mean": round(float(np.mean(ious)), 3),
                   "iou_ge_0.9": ge, "smaller_inside_mean": round(float(np.mean([v[1] for v in values])), 3),
                   "principle1": ge * 2 > len(values)}
            pair_rows.append(row)
            if row["principle1"]:
                finer = FINER.get((cls, a, b)) or FINER.get((cls, b, a)) or (a if area[a] < area[b] else b)
                other = b if finer == a else a
                proposals.append({"class": cls, "element": finer, "principle": "1",
                                  "evidence": f"{other} との IoU が 0.9 以上の画像 {ge}/{len(values)}（両方にマスクがある画像、"
                                              f"全 {n} 枚）、IoU 平均 {row['iou_mean']:.2f}"})
        by_element = {r["element"]: r for r in element_rows if r["class"] == cls}
        for element, entry in table.items():
            r = by_element[element]
            note = (f"検出 {r['detected_0.3']}/{n}、マスク {r['mask_kept']}/{n}"
                    + (f"、物体を覆う割合 平均 {r['cover_mean']:.2f}" if r["mask_kept"] else "")
                    + (f"、面積の上限で除かれた {r['area_rejected']}/{n}" if r["area_rejected"] else ""))
            if entry["category"] == "pattern":
                proposals.append({"class": cls, "element": element, "principle": "2", "evidence": f"pattern（質感）。{note}"})
            elif entry["category"] != "region" and entry["category"] not in ("convention", "context") and (
                    (r["mask_kept"] and r["cover_mean"] >= 0.5) or r["area_rejected"] * 2 > max(r["detected_0.3"], 1)):
                proposals.append({"class": cls, "element": element, "principle": "2", "evidence": f"体全体に近い。{note}"})
            if entry["category"] in ("convention", "context"):
                linear = "線状で SAM 3 の領域にならない。" if element in LINEAR else ""
                proposals.append({"class": cls, "element": element, "principle": "3",
                                  "evidence": f"{entry['category']}（表で include false）。{linear}{note}"})
        mine = [p for p in proposals if p["class"] == cls]
        new = {p["element"]: p["principle"] for p in mine if p["principle"] in ("1", "2")}
        prev = PREVIOUS.get(cls, {})
        diff = ([f"今回だけ：{e}（原則 {p}）" for e, p in new.items() if e not in prev]
                + [f"前回だけ：{e}（原則 {p}）" for e, p in prev.items() if e not in new]
                + [f"原則が変わった：{e}（前回 {prev[e]} → 今回 {new[e]}）" for e in new if e in prev and prev[e] != new[e]])
        per_class_md += [f"## {cls}（{n} 枚）", "", "| 要素 | 原則 | 根拠の数値 |", "|---|---|---|"]
        per_class_md += [f"| {p['element']} | {p['principle']} | {p['evidence']} |" for p in mine]
        per_class_md += ["", "前回の案との違い：" + ("、".join(diff) if diff else "なし"), ""]
    md += ["## 特に見てほしい要素（重ねた画像に黄色の帯）", "", "| 要素 | 種類 | 検出 | マスク | 面積の上限で除かれた | 覆う割合の平均 | 画像 |",
           "|---|---|---|---|---|---|---|"]
    for r in element_rows:
        if r["marked"]:
            md.append(f"| {r['class']}/{r['element']} | {r['marked']} | {r['detected_0.3']}/{r['images']} | {r['mask_kept']}/{r['images']} "
                      f"| {r['area_rejected']} | {r['cover_mean']} | overlays/{r['class']}/{r['class']}_{r['element']}.jpg |")
    md += [""] + per_class_md
    md += ["## 重なりの組（IoU 平均 0.5 以上、または 0.9 以上の画像がある組）", "",
           "| class | 組 | 両方あり | IoU 平均 | IoU ≥ 0.9 | 小さい方が入る割合 | 原則 1 |", "|---|---|---|---|---|---|---|"]
    md += [f"| {p['class']} | {p['a']} / {p['b']} | {p['images_both']} | {p['iou_mean']:.2f} | {p['iou_ge_0.9']} "
           f"| {p['smaller_inside_mean']:.2f} | {'○' if p['principle1'] else ''} |"
           for p in pair_rows if p["iou_mean"] >= 0.5 or p["iou_ge_0.9"]]
    md += ["", "## 要素ごとの数値", "", "| class | element | category | include | 検出 | マスク | 面積の上限 | 平均 score | 覆う割合 |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['class']} | {r['element']} | {r['category']} | {r['include']} | {r['detected_0.3']}/{r['images']} "
           f"| {r['mask_kept']}/{r['images']} | {r['area_rejected']} | {r['mean_score']} | {r['cover_mean']} |" for r in element_rows]
    summary = OUT / "summary"
    write_csv(summary / "elements.csv", element_rows)
    write_csv(summary / "pairs.csv", pair_rows)
    write_csv(summary / "proposals.csv", proposals)
    (summary / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    incomplete = [c for c in CLASSES if len(list((OUT / "per_image" / c).glob("*.json"))) < PER_CLASS]
    if incomplete:
        print("incomplete classes:", incomplete)


if __name__ == "__main__":
    main()
