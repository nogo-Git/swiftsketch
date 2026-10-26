"""Elements of the ten class tables that the three exclusion principles may remove (report only).

  1. a finer version of a larger part that gets almost the same mask
  2. a texture, or an element whose mask becomes the whole body
  3. convention and context (already include false in every table)

Uses the SAM3 masks of the 50 evaluation images as the C2 runs read them
(outputs/review_c2c3/runs/C2_n16_s0 meta.json, its _semantic_cache, mapped to the
original frame as in make_review_c2c3_figure.py) and the object mask of the sample
npz. Only elements of configs/element_weights/<class>.json are looked at; the
tables are not changed.

  pairs     every pair of elements with masks in the same image: IoU, and the
            share of the smaller mask inside the larger one
  per element  images with a detection above 0.3, images with a mask, the share of
            the object mask it covers, its mask_verification status

Flags (the thresholds are for listing, not decisions):
  principle 1  a pair with mean IoU >= 0.5 or IoU >= 0.9 in some image
  principle 2  category pattern, or a mean object cover >= 0.5
  principle 3  category convention or context with include true

Writes outputs/exclusion_principles/{pairs,elements}.csv and summary.md.
"""

import csv
import glob
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3_summary import to_original  # noqa: E402

RUNS = REPO / "outputs/review_c2c3/runs"
OUT = REPO / "outputs/exclusion_principles"
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower", "guitar", "horse", "house", "rabbit", "teapot")


def main():
    verification = json.loads((REPO / "configs/mask_verification.json").read_text(encoding="utf-8"))["elements"]
    pair_rows, element_rows, md = [], [], ["# 3 つの原則に当てはまりそうな要素（評価画像、既存の SAM3 のキャッシュ）", ""]
    for cls in CLASSES:
        table = json.loads((REPO / f"configs/element_weights/{cls}.json").read_text(encoding="utf-8"))["elements"]
        metas = sorted(glob.glob(str(RUNS / f"C2_n16_s0/{cls}/*/*/meta.json")))
        detected, cover = defaultdict(int), defaultdict(list)
        pairs = defaultdict(list)
        for path in metas:
            run = Path(path).parent
            meta = json.loads(Path(path).read_text(encoding="utf-8"))
            config = np.load(run / "config.npy", allow_pickle=True).item()
            entry = RUNS / "_semantic_cache" / meta["cache_hash"]
            seg = json.loads((entry / f"segmentation_{meta['segmentation_key']}.json").read_text(encoding="utf-8"))
            for row in seg["elements"]:
                if row["element_id"] in table:
                    detected[row["element_id"]] += bool(row["sam3_detected"])
            with np.load(entry / f"masks_{meta['segmentation_key']}.npz") as archive:
                masks = {str(name): to_original(archive[f"mask_{i:04d}"], config)
                         for i, name in enumerate(archive["names"]) if str(name) in table}
            fg = np.load(REPO / f"SDXL_samples/{cls}/{run.parent.name}.npz", allow_pickle=True)["mask"] > 0
            for name, mask in masks.items():
                cover[name].append(float((mask & fg).sum() / fg.sum()))
            for a, b in itertools.combinations(sorted(masks, key=list(table).index), 2):
                inter = float((masks[a] & masks[b]).sum())
                union = float((masks[a] | masks[b]).sum())
                small = float(min(masks[a].sum(), masks[b].sum()))
                pairs[(a, b)].append((inter / union if union else 0.0, inter / small if small else 0.0))
        n_images = len(metas)
        flagged = []
        for (a, b), values in pairs.items():
            ious = [v[0] for v in values]
            inside = [v[1] for v in values]
            row = {"class": cls, "a": a, "b": b, "images_both": len(values), "iou_mean": round(float(np.mean(ious)), 3),
                   "iou_max": round(max(ious), 3), "iou_ge_0.9": sum(v >= 0.9 for v in ious),
                   "smaller_inside_mean": round(float(np.mean(inside)), 3)}
            pair_rows.append(row)
            if row["iou_mean"] >= 0.5 or row["iou_ge_0.9"]:
                flagged.append((f"{a} / {b}", "1", f"IoU 平均 {row['iou_mean']:.2f}（両方ある {len(values)} 枚中 "
                                f"{row['iou_ge_0.9']} 枚で 0.9 以上）、小さい方が大きい方に入る割合 {row['smaller_inside_mean']:.2f}"))
        for name, entry in table.items():
            status = verification.get(f"{cls}/{name}", {}).get("status", "")
            row = {"class": cls, "element": name, "category": entry["category"], "include": entry["include"],
                   "images": n_images, "detected": detected.get(name, 0), "with_mask": len(cover.get(name, [])),
                   "cover_mean": round(float(np.mean(cover[name])), 3) if cover.get(name) else "",
                   "cover_max": round(max(cover[name]), 3) if cover.get(name) else "", "verification": status}
            element_rows.append(row)
            note = f"検出 {row['detected']}/{n_images}、マスク {row['with_mask']}/{n_images}" + (
                f"、物体を覆う割合 平均 {row['cover_mean']:.2f}（最大 {row['cover_max']:.2f}）" if row["with_mask"] else "") + (
                f"、mask_verification: {status}" if status else "")
            if entry["category"] == "pattern":
                flagged.append((name, "2", f"pattern（質感）。{note}"))
            elif row["with_mask"] and row["cover_mean"] >= 0.5 and entry["category"] != "region":
                flagged.append((name, "2", f"体全体に近い。{note}"))
            if entry["category"] in ("convention", "context") and entry["include"]:
                flagged.append((name, "3", f"{entry['category']} なのに include true"))
        md += [f"## {cls}（{n_images} 枚）", ""]
        if flagged:
            md += ["| 要素 | 原則 | 根拠 |", "|---|---|---|"] + [f"| {e} | {p} | {why} |" for e, p, why in flagged]
        else:
            md.append("当てはまりそうな要素なし。")
        md.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs", pair_rows), ("elements", element_rows)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
