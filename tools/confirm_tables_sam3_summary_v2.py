"""Exclusion proposals from tools/confirm_tables_sam3.py, recounted with the rules of 10/27 (no GPU).

Same inputs as confirm_tables_sam3_summary.py (OUT/per_image, the masks of
OUT/runs/_semantic_cache, the object mask of each npz); OUT/summary/ is not changed.

  principle 1  pairs of two elements of category part (region elements such as body
               and head are not compared; pattern, convention and context elements
               are removed by principles 2 and 3): IoU >= 0.9 in at least 11 of the
               20 confirmation images (images without both masks count as below).
               The finer element is the one with the smaller mean mask area over the
               images where both have a mask.
  principle 2  category pattern only (mane and other parts are not removed: a mask
               that is nearly the whole object is dropped at run time by
               max_part_area_ratio)
  principle 3  category convention or context

Compared with the earlier proposal from the evaluation images (PREVIOUS of
confirm_tables_sam3_summary.py, the ten evaluation classes) and with the include
column of configs/element_weights_draft/ (bird, cat, dog, lion).

Writes OUT/summary_v2/{pairs,proposals}.csv and summary.md, and
OUT/visual_check_v2.zip: PNG overlays <class>_<element>.png (1 element per file,
the 20 images) of the elements to look at, 20 MB in all.
"""

import csv
import itertools
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from confirm_tables_sam3 import CLASSES, DRAFT, OUT, PER_CLASS, TRAIN_CLASSES, source_table  # noqa: E402
from confirm_tables_sam3_summary import PREVIOUS, LINEAR, load, write_csv  # noqa: E402
from draft_tables_sam3_summary import TILE, tile  # noqa: E402

SUMMARY = OUT / "summary_v2"
ZIP = OUT / "visual_check_v2.zip"
ZIP_BYTES = 20 * 1000 * 1000
IOU = 0.9
MIN_IMAGES = PER_CLASS // 2 + 1  # 11 of 20
DRAFT_CLASSES = ("bird", "cat", "dog", "lion")
RARELY_DETECTED = ("bird/crest", "cat/whisker_pads", "dog/teeth", "house/garage", "house/door_knob")


def to_look_at():
    """{class/element: why} of the overlays for the zip, without principle 1 (added later)."""
    verification = json.loads((REPO / "configs/mask_verification.json").read_text(encoding="utf-8"))["elements"]
    todo = json.loads((DRAFT / "mask_verification_todo.json").read_text(encoding="utf-8"))["elements"]
    out = defaultdict(list)
    for key, value in verification.items():
        out[key].append(f"研究会の目視確認（{value.get('status')}）")
    for key in todo:
        out[key].append("mask_verification_todo")
    out["lion/mane"].append("lion の mane")
    for key in RARELY_DETECTED:
        out[key].append("確認用の画像でほとんど検出されない")
    return out


def grid(tiles, title, banner):
    cols = 5
    head = 20 + (18 if banner else 0)
    im = Image.new("RGB", (cols * TILE, ((len(tiles) + cols - 1) // cols) * TILE + head), "white")
    draw = ImageDraw.Draw(im)
    draw.text((4, 4), title, fill=(0, 0, 0))
    if banner:
        draw.rectangle([0, 20, cols * TILE, 37], fill=(255, 200, 0))
        draw.text((4, 22), banner, fill=(0, 0, 0))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % cols) * TILE, head + (i // cols) * TILE))
    return im


def png_bytes(im, budget):
    """PNG of im, with fewer colours and then a smaller size until it fits the budget."""
    for scale in (1.0, 0.85, 0.7, 0.55):
        small = im if scale == 1.0 else im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        for colours in (None, 256, 128, 64):
            out = small if colours is None else small.quantize(colours, method=Image.MEDIANCUT)
            buf = io.BytesIO()
            out.save(buf, format="PNG", optimize=True)
            if buf.tell() <= budget:
                return buf.getvalue()
    raise RuntimeError("overlay does not fit the budget")


def main():
    look = to_look_at()
    pair_rows, proposals, md_classes = [], [], []
    renders = {}  # class/element -> (tiles, title)
    for cls in CLASSES:
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "per_image" / cls).glob("*.json"))]
        recs.sort(key=lambda r: Path(r["target"]).name)
        n = len(recs)
        table = json.loads(source_table(cls).read_text(encoding="utf-8"))["elements"]
        parts = [e for e, v in table.items() if v["category"] == "part"]
        pairs = defaultdict(list)
        tiles = defaultdict(list)
        for record in recs:
            image, _, masks = load(record)
            scores = {e["element_id"]: e["sam3_score"] or 0.0 for e in record["elements"]}
            for element in table:
                tiles[element].append(tile(image, masks.get(element), f"{record['sample']} {scores.get(element, 0):.2f}"
                                           + ("" if element in masks else " (none)")))
            for a, b in itertools.combinations([e for e in parts if e in masks], 2):
                inter = float((masks[a] & masks[b]).sum())
                union = float((masks[a] | masks[b]).sum())
                pairs[(a, b)].append((inter / union if union else 0.0, float(masks[a].sum()), float(masks[b].sum())))
        for element, entry in table.items():
            renders[f"{cls}/{element}"] = (tiles[element], f"{cls} / {element} ({entry['category']}), "
                                           f"include={entry['include']}, red = SAM3 mask kept")
        mine = []
        for (a, b), values in pairs.items():
            ge = sum(v[0] >= IOU for v in values)
            area_a, area_b = float(np.mean([v[1] for v in values])), float(np.mean([v[2] for v in values]))
            finer, other = (a, b) if area_a < area_b else (b, a)
            row = {"class": cls, "a": a, "b": b, "images": n, "images_both": len(values),
                   "iou_mean_both": round(float(np.mean([v[0] for v in values])), 3), "iou_ge_0.9": ge,
                   "area_a": round(area_a), "area_b": round(area_b), "finer": finer, "principle1": ge >= MIN_IMAGES}
            pair_rows.append(row)
            if row["principle1"]:
                mine.append({"class": cls, "element": finer, "principle": "1", "partner": other,
                             "evidence": f"{other} との IoU が 0.9 以上の画像 {ge}/{n}（両方にマスク {len(values)} 枚、"
                                         f"IoU 平均 {row['iou_mean_both']:.2f}、平均の面積 {finer} {min(area_a, area_b):.0f}"
                                         f" < {other} {max(area_a, area_b):.0f} px）"})
        for element, entry in table.items():
            if entry["category"] == "pattern":
                mine.append({"class": cls, "element": element, "principle": "2", "partner": "",
                             "evidence": "category pattern（質感）"})
            elif entry["category"] in ("convention", "context"):
                linear = "。線状で SAM 3 の領域にならない" if element in LINEAR else ""
                mine.append({"class": cls, "element": element, "principle": "3", "partner": "",
                             "evidence": f"category {entry['category']}{linear}"})
        mine.sort(key=lambda p: p["principle"])
        proposals += mine
        for p in mine:
            if p["principle"] == "1":
                look[f"{cls}/{p['element']}"].append(f"原則 1 で除く案（相手 {p['partner']}）")
                look[f"{cls}/{p['partner']}"].append(f"原則 1 の相手（{p['element']} を除く案）")
        removed = {}
        for p in mine:
            removed.setdefault(p["element"], p["principle"])
        if cls in DRAFT_CLASSES:
            draft = {e for e, v in json.loads((DRAFT / f"{cls}.json").read_text(encoding="utf-8"))["elements"].items()
                     if not v["include"]}
            diff = ([f"今回だけ除く：{e}（原則 {p}）" for e, p in removed.items() if e not in draft]
                    + [f"下書きだけ除く：{e}" for e in draft if e not in removed])
            label = "4 クラスの下書き（include false）との違い"
        else:
            prev = PREVIOUS.get(cls, {})
            new = {e: p for e, p in removed.items() if p in ("1", "2")}
            diff = ([f"今回だけ：{e}（原則 {p}）" for e, p in new.items() if e not in prev]
                    + [f"前回だけ：{e}（原則 {p}）" for e, p in prev.items() if e not in new]
                    + [f"原則が変わった：{e}（前回 {prev[e]} → 今回 {new[e]}）" for e in new if e in prev and prev[e] != new[e]])
            label = "前回の評価画像での案（原則 1・2）との違い" if cls not in TRAIN_CLASSES else \
                "前回の案（原則 1・2）との違い"
        md_classes += [f"## {cls}（{n} 枚）", "", "| 要素 | 原則 | 根拠の数値 |", "|---|---|---|"]
        md_classes += [f"| {p['element']} | {p['principle']} | {p['evidence']} |" for p in mine]
        md_classes += ["", f"{label}：" + ("、".join(diff) if diff else "なし"), ""]

    SUMMARY.mkdir(parents=True, exist_ok=True)
    write_csv(SUMMARY / "pairs.csv", pair_rows)
    write_csv(SUMMARY / "proposals.csv", proposals)
    keys = [k for k in renders if k in look]
    missing = sorted(set(look) - set(renders))
    budget = (ZIP_BYTES - 200_000) // max(len(keys), 1)
    with zipfile.ZipFile(ZIP.with_suffix(".zip.tmp"), "w", zipfile.ZIP_STORED) as z:
        for key in keys:
            tiles, title = renders[key]
            banner = " / ".join(dict.fromkeys(look[key]))
            z.writestr(key.replace("/", "_") + ".png", png_bytes(grid(tiles, title, banner), budget))
    ZIP.with_suffix(".zip.tmp").rename(ZIP)
    md = ["# クラスの表の見直し（集計し直し）：確認用の画像での SAM 3（14 クラス × 20 枚、評価画像は使わない）", "",
          f"- 原則 1：category part の要素どうし。IoU ≥ {IOU} の画像が {MIN_IMAGES}/{PER_CLASS} 枚以上なら、"
          "両方にマスクがある画像で平均の面積が小さい方を除く。region の要素は比べない。",
          "- 原則 2：category pattern の要素だけ。", "- 原則 3：category convention・context の要素。", ""]
    md += md_classes
    md += ["## 原則 1 の組（IoU ≥ 0.9 の画像がある組）", "",
           "| class | 組 | IoU ≥ 0.9（/20） | 両方あり | IoU 平均（両方あり） | 細かい方 | 原則 1 |", "|---|---|---|---|---|---|---|"]
    md += [f"| {p['class']} | {p['a']} / {p['b']} | {p['iou_ge_0.9']} | {p['images_both']} | {p['iou_mean_both']:.2f} "
           f"| {p['finer']} | {'○' if p['principle1'] else ''} |" for p in pair_rows if p["iou_ge_0.9"]]
    md += ["", f"## 目視確認用（{ZIP.relative_to(REPO)}、{len(keys)} 枚）", "", "| ファイル | 理由 |", "|---|---|"]
    md += [f"| {k.replace('/', '_')}.png | {' / '.join(dict.fromkeys(look[k]))} |" for k in keys]
    if missing:
        md += ["", "表にない要素（画像なし）：" + "、".join(missing)]
    (SUMMARY / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"zip {ZIP.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
