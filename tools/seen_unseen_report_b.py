#!/usr/bin/env python3
"""Report (b) of the Seen / Unseen large evaluation: the Unseen 800 images and their SAM 3 elements.

Per class: the seed range of the kept images, the rejected seeds by reason (<class>/rejected.txt),
the masks that touch the bottom edge of the image (any mask pixel (0 / 1) in the last row; also those
whose bottom row is covered over >= 50 % of the width), SAM 3 K and detected elements, and a contact
sheet of 10 images (every 10th kept seed: image with the mask outline in red, seed, K, detected / K).

Output (new files only): outputs/seen_unseen_large/report_b/{summary.md, sheet_<class>.png}
Usage: ~/miniconda3/envs/nerf/bin/python tools/seen_unseen_report_b.py
"""
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1] / "outputs/seen_unseen_large"
DATA, SAM3, OUT = BASE / "unseen_data", BASE / "v2_unseen/sam3", BASE / "report_b"
CLASSES = ["airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot"]
TILE = 256


def outline(mask):
    m = mask > 0
    edge = np.zeros_like(m)
    edge[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return edge


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["| クラス | 採用 | 乱数の範囲 | 却下（物体数・大きさ） | 下の縁に接する（うち幅 50 % 以上） | SAM 3 の K（平均、範囲） | 検出された構成要素 |",
            "|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        files = sorted(DATA.glob(f"{cls}/{cls}_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        seeds = [int(p.stem.split("_")[1]) for p in files]
        rej = Counter(line.split()[1] for line in (DATA / cls / "rejected.txt").read_text().splitlines() if line.strip())
        touch = wide = 0
        ks, det, tot = [], 0, 0
        tiles = []
        for i, p in enumerate(files):
            d = np.load(p, allow_pickle=True)
            mask = d["mask"]
            last = mask[-1] > 0
            touch += bool(last.any())
            wide += last.mean() >= 0.5
            js = json.loads((SAM3 / cls / f"{p.stem}.json").read_text())
            k = js["K"]
            nd = sum(e["sam3_detected"] for e in js["elements"])
            ks.append(k)
            det += nd
            tot += len(js["elements"])
            if i % 10 == 0:
                img = Image.open(io.BytesIO(d["image"].item())).convert("RGB").resize(mask.shape[::-1])
                a = np.asarray(img).copy()
                a[outline(mask)] = (255, 0, 0)
                t = Image.fromarray(a).resize((TILE, TILE))
                dr = ImageDraw.Draw(t)
                dr.rectangle((0, 0, TILE, 14), fill=(255, 255, 255))
                dr.text((3, 2), f"{seeds[i]}  K={k} det {nd}/{len(js['elements'])}", fill=(0, 0, 0))
                tiles.append(t)
        sheet = Image.new("RGB", (TILE * 5, TILE * 2), "white")
        for j, t in enumerate(tiles[:10]):
            sheet.paste(t, ((j % 5) * TILE, (j // 5) * TILE))
        sheet.save(OUT / f"sheet_{cls}.png")
        rows.append(f"| {cls} | {len(files)} | {min(seeds)}〜{max(seeds)} | {sum(rej.values())}"
                    f"（{rej.get('objects', 0)}・{rej.get('size', 0)}） | {touch}（{wide}） | "
                    f"{np.mean(ks):.1f}（{min(ks)}〜{max(ks)}） | {det}/{tot} |")
    text = ("# 報告 (b)：Unseen 800 枚と SAM 3\n\n出典：`unseen_data/<class>/*.npz`・`rejected.txt`、"
            "`v2_unseen/sam3/<class>/*.json`（tools/seen_unseen_report_b.py）。一覧画像は採用した乱数の 10 枚ごと"
            "（赤はマスクの輪郭）。\n\n" + "\n".join(rows) + "\n")
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
