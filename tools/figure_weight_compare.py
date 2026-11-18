"""Comparison figure for the progress report: input | (ii) 500 | (iii) 500 | (iii) + weighted L_points a=1 | a=3.

Rows (n 32, seed 0, width 5.0, held-out 600, from the existing evaluations final_3000 and final_wpoints, no new
inference): a cat whose legs come back with the weighting, an elephant whose eye comes back, a lion whose eyes do
not. The images were chosen from the per-element recalls (element_recall*.csv) and by eye. Only the column headers
are drawn in the figure; the IDs and the recalls go to the text file.

Usage: python tools/figure_weight_compare.py   ->  outputs/figures_1118/weight_compare.{png,txt}
"""

import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
EV = REPO / "outputs/swiftsketch_eval"
DATA = REPO / "outputs/swiftsketch_data/heldout"
OUT = REPO / "outputs/figures_1118"
METHODS = (  # (header, key in the csv, generation root)
    ("(ii)", "cond_ii", EV / "final_3000/gen/cond_ii"),
    ("(iii)", "cond_iii", EV / "final_3000/gen/cond_iii"),
    ("α=1", "cond_iii_a1_d4_stroke0.5_norm", EV / "final_wpoints/gen/cond_iii_a1_d4_stroke0.5_norm"),
    ("α=3", "cond_iii_a3_d4_stroke0.5_norm", EV / "final_wpoints/gen/cond_iii_a3_d4_stroke0.5_norm"),
)
ROWS = (  # (class, sample, element, what the row shows)
    ("cat", "cat_691", "legs", "重み付けで脚が戻った例"),
    ("elephant", "elephant_504", "eye", "重み付けで目が戻った例"),
    ("lion", "lion_718", "eyes", "重み付けでも目が戻らない例"),
)
N, SEED = 32, 0
ELEMENT_CSVS = (EV / "final_3000/summary/element_recall_500.csv", EV / "final_wpoints/summary/element_recall.csv")
IMAGE_CSVS = (EV / "final_3000/summary/per_image.csv", EV / "final_wpoints/summary/per_image.csv")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CELL, GAP, HEAD = 512, 24, 110


def read(paths):
    rows = []
    for p in paths:
        with p.open(newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def numbers():
    keys = {k for _, k, _ in METHODS}
    elem = [r for r in read(ELEMENT_CSVS) if r["method"] in keys and int(r["n"]) == N]
    img = [r for r in read(IMAGE_CSVS) if r["method"] in keys and int(r["n"]) == N and r["set"] == "heldout"
           and r["width"] == "w5"]
    out = []
    for c, s, e, what in ROWS:
        rec = {}
        for _, k, _ in METHODS:
            v0 = [float(r["recall"]) for r in elem if (r["sample"], r["element"], r["method"], int(r["seed"])) == (s, e, k, SEED)]
            v3 = [float(r["recall"]) for r in elem if (r["sample"], r["element"], r["method"]) == (s, e, k)]
            r0 = [float(r["R_elem"]) for r in img if (r["sample"], r["method"], int(r["seed"])) == (s, k, SEED)]
            if len(v0) != 1 or len(r0) != 1 or len(v3) != 3:
                raise SystemExit(f"{s} {e} {k}: {len(v0)} / {len(v3)} element rows, {len(r0)} image rows")
            rec[k] = (v0[0], sum(v3) / 3, r0[0])
        out.append((c, s, e, what, rec))
    return out


def figure(path):
    font = ImageFont.truetype(FONT, 64, index=0)
    heads = ["入力"] + [h for h, _, _ in METHODS]
    cols = len(heads)
    img = Image.new("RGB", (cols * CELL + (cols + 1) * GAP, HEAD + len(ROWS) * (CELL + GAP)), "white")
    dr = ImageDraw.Draw(img)
    for j, t in enumerate(heads):
        x = GAP + j * (CELL + GAP) + CELL // 2
        dr.text((x, HEAD // 2 + 4), t, fill="black", font=font, anchor="mm")
    for i, (c, s, _, _) in enumerate(ROWS):
        y = HEAD + i * (CELL + GAP)
        with np.load(DATA / c / f"{s}.npz", allow_pickle=True) as z:
            cells = [Image.open(io.BytesIO(z["image"].item())).convert("RGB")]
        for _, _, root in METHODS:
            cells.append(Image.open(root / f"heldout/s{SEED}" / c / s / f"n{N}_s{SEED}_w5.png").convert("RGB"))
        for j, im in enumerate(cells):
            img.paste(im.resize((CELL, CELL), Image.LANCZOS), (GAP + j * (CELL + GAP), y))
    img.save(path, dpi=(300, 300))
    return img.size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = numbers()
    size = figure(OUT / "weight_compare.png")
    lines = [
        "weight_compare.png：入力 | (ii) 500 枚 | (iii) 500 枚 | (iii)+重み付け α=1 | α=3",
        f"held-out 600 枚から，n = {N}，seed = {SEED}，線の太さ 5.0（評価の生成をそのまま使用，新しい推論なし）",
        f"画像 {size[0]} x {size[1]} px，300 dpi，セル {CELL} px",
        "",
        "数値は構成要素の再現率（行の構成要素，seed 0）．括弧内は seed 0〜2 の平均，R_elem はその画像の構成要素の再現率（全要素，seed 0）",
        "",
    ]
    for c, s, e, what, rec in rows:
        lines.append(f"行：{c} {s}（{what}，要素 {e}）")
        for h, k, _ in METHODS:
            v0, v3, r0 = rec[k]
            lines.append(f"  {h:6s} {e} {v0:.3f}（{v3:.3f}）  R_elem {r0:.3f}")
        lines.append("")
    (OUT / "weight_compare.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
