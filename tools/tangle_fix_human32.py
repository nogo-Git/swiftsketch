"""Task 7 follow-up: a human check of the strokes NOT flagged by r2 that Claude judged T.

  python tools/tangle_fix_human32.py build
      From the 80 control strokes of blind_all (KEY_all.csv kind=control) take the 16
      judged T in judge_all_filled.csv and 16 judged L (random, seed 20261107); shuffle
      (same seed) and number h01..h32. Per stroke 4 panels: the whole input with the
      stroke in red; a zoom (stroke bbox x2) of the input with the stroke; the same zoom
      with the part contours (SAM 3 instances, one colour each) and the stroke; the same
      zoom with the start (circle) and end (triangle) of the stroke. 4 strokes per page.
      Writes analysis/blind_human32/for_judge/ (page*.png, judge_human32.csv with id,
      judgement, note blank, README_human.md), KEY_human32.csv outside it, and
      for_judge.zip (without the key).
  python tools/tangle_fix_human32.py summarize FILLED_CSV
      Agreement with Claude for the T 16 and the L 16, and how many of the T 16 the human
      also judged T. Writes analysis/blind_human32/summary_human32.md.
"""

from __future__ import annotations

import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from tangle_common import PALETTE, TEACHER, cache_dir_for, load_instances, sample_bezier  # noqa: E402
from tangle_fix_blind_all import final_state, run_dir  # noqa: E402
from tangle_figures import opt_frame_image  # noqa: E402

AN = ROOT / "outputs/tangle_fix/analysis"
SRC = AN / "blind_all"
OUT = AN / "blind_human32"
FJ = OUT / "for_judge"
SEED = 20261107
T = 360
PER_PAGE = 4

README = """# 判定の手引き（32 本）

各行の 4 つの図は、同じ 1 本の線（赤）を示しています。
1. 入力画像の全体と赤い線
2. 拡大図：線の外接矩形を 2 倍に広げた範囲の入力画像と赤い線
3. 2 と同じ範囲に、部位の輪郭（SAM 3 のインスタンスごとに色分け）と赤い線を重ねたもの
4. 2 と同じ範囲に、赤い線の始点（●）と終点（▲）を付けたもの

`judge_human32.csv` の judgement に、次のどれかを記入してください（note は自由）。
- **T**：画像にない線です。隣の部位への橋渡しや、画像にないループがこれにあたります。
  - 片側が脚の中を通る線や、途中で閉じる線も T です。
- **L**：画像の線（輪郭・縁・地面など）に沿う線です。
  - 脚の左右の縁に沿う U 字は、脚の輪郭なので L です。
- **A**：どちらとも決められない線です。
"""


def font(size=16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def zoom_box(pts):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0, 32.0) * 2.0 / 2
    return cx - half, cy - half, cx + half, cy + half


def crop_zoom(img, box):
    """Crop box (may exceed the image; outside stays white) and resize to T x T."""
    side = int(round(box[2] - box[0])) + 1
    out = Image.new("RGB", (side, side), "white")
    bx = [int(round(v)) for v in box]
    ix0, iy0, ix1, iy1 = max(bx[0], 0), max(bx[1], 0), min(bx[2], img.width), min(bx[3], img.height)
    if ix1 > ix0 and iy1 > iy0:
        out.paste(img.crop((ix0, iy0, ix1, iy1)), (ix0 - bx[0], iy0 - bx[1]))
    return out.resize((T, T), Image.BILINEAR)


def to_zoom(pts, box):
    s = T / (box[2] - box[0])
    return [((p[0] - box[0]) * s, (p[1] - box[1]) * s) for p in pts]


def contour_image(insts, size):
    arr = np.zeros((size, size, 4), np.uint8)
    for k, it in enumerate(insts):
        c = ndimage.binary_dilation(it["contour"], iterations=1)
        arr[c] = PALETTE[k % len(PALETTE)] + (255,)
    return Image.fromarray(arr, "RGBA")


def panels(cls, sample, cond, stroke):
    npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
    insts = load_instances(cache_dir_for(cls, sample), npz["mask"])
    cp, _, _, A = final_state(cond, cls, sample, insts)
    img = opt_frame_image(Image.open(run_dir(cond, cls, sample) / "input.png").convert("RGB"), A)
    pts = sample_bezier(cp, 128)[stroke]
    box = zoom_box(pts)
    # 1 whole
    p1 = img.copy()
    ImageDraw.Draw(p1).line([tuple(p) for p in pts], fill=(230, 0, 0), width=4)
    p1 = p1.resize((T, T), Image.BILINEAR)
    # 2 zoom
    zp = to_zoom(pts, box)
    p2 = crop_zoom(img, box)
    ImageDraw.Draw(p2).line(zp, fill=(230, 0, 0), width=4)
    # 3 zoom + contours
    faint = Image.blend(img, Image.new("RGB", img.size, "white"), 0.55)
    base = faint.convert("RGBA")
    base.alpha_composite(contour_image(insts, img.width))
    p3 = crop_zoom(base.convert("RGB"), box)
    ImageDraw.Draw(p3).line(zp, fill=(230, 0, 0), width=4)
    # 4 zoom + start / end
    p4 = crop_zoom(img, box)
    d = ImageDraw.Draw(p4)
    d.line(zp, fill=(230, 0, 0), width=4)
    (sx, sy), (ex, ey) = zp[0], zp[-1]
    r = 9
    d.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    d.polygon([(ex, ey - r - 2), (ex - r - 1, ey + r), (ex + r + 1, ey + r)], fill=(0, 200, 255), outline=(0, 0, 0))
    return [p1, p2, p3, p4]


def build():
    J = {r["id"]: r for r in csv.DictReader(open(SRC / "judge_all_filled.csv", encoding="utf-8"))}
    K = [k for k in csv.DictReader(open(SRC / "KEY_all.csv", encoding="utf-8")) if k["kind"] == "control"]
    t = [k for k in K if J[k["id"]]["judgement"] == "T"]
    l = [k for k in K if J[k["id"]]["judgement"] == "L"]
    rng = np.random.default_rng(SEED)
    l_pick = [l[i] for i in sorted(rng.choice(len(l), size=len(t), replace=False))]
    items = [("T16", k) for k in t] + [("L16", k) for k in l_pick]
    order = rng.permutation(len(items))
    FJ.mkdir(parents=True, exist_ok=True)
    key, judge, rows = [], [], []
    fnt = font()
    for j, i in enumerate(order, 1):
        group, k = items[i]
        hid = f"h{j:02d}"
        cls = J[k["id"]]["cls"]
        key.append(dict(id=hid, group=group, orig_id=k["id"], cond=k["cond"], sample=k["sample"], stroke=k["stroke"],
                        claude_judgement=J[k["id"]]["judgement"], claude_note=J[k["id"]]["note"]))
        judge.append(dict(id=hid, judgement="", note=""))
        ps = panels(cls, k["sample"], k["cond"], int(k["stroke"]))
        row = Image.new("RGB", (4 * T + 30, T + 30), "white")
        for q, p in enumerate(ps):
            row.paste(p, (q * (T + 10), 30))
        ImageDraw.Draw(row).text((4, 6), f"{hid}  {cls}", fill=(0, 0, 0), font=fnt)
        rows.append(row)
    n_pages = (len(rows) + PER_PAGE - 1) // PER_PAGE
    pages = []
    for p in range(n_pages):
        page = Image.new("RGB", (4 * T + 30, 40 + (T + 30) * PER_PAGE), "white")
        for r, im in enumerate(rows[p * PER_PAGE:(p + 1) * PER_PAGE]):
            page.paste(im, (0, 40 + r * (T + 30)))
        ImageDraw.Draw(page).text((4, 8), f"page {p + 1} / {n_pages}   1 whole | 2 zoom (bbox x2) | "
                                          "3 zoom + part contours | 4 zoom + start (circle) / end (triangle)",
                                  fill=(0, 0, 0), font=fnt)
        path = FJ / f"page{p + 1:02d}.png"
        page.save(path)
        pages.append(path)
    with open(FJ / "judge_human32.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "judgement", "note"])
        w.writeheader()
        w.writerows(judge)
    (FJ / "README_human.md").write_text(README, encoding="utf-8")
    with open(OUT / "KEY_human32.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(key[0]))
        w.writeheader()
        w.writerows(key)
    with zipfile.ZipFile(OUT / "for_judge.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(FJ.iterdir()):
            z.write(p, f"for_judge/{p.name}")
    print(f"T {len(t)}, L picked {len(l_pick)} (of {len(l)}), pages {n_pages}")


def summarize(filled):
    H = {r["id"]: r["judgement"].strip().upper() for r in csv.DictReader(open(filled, encoding="utf-8"))}
    K = list(csv.DictReader(open(OUT / "KEY_human32.csv", encoding="utf-8")))
    missing = [k["id"] for k in K if H.get(k["id"], "") not in ("T", "L", "A")]
    md = [f"人の判定：{filled}（未判定 {len(missing)} 本 {missing[:5]}）\n"]
    for g in ("T16", "L16"):
        kk = [k for k in K if k["group"] == g]
        c = Counter(H.get(k["id"], "") for k in kk)
        agree = sum(H.get(k["id"]) == k["claude_judgement"] for k in kk)
        md.append(f"- {g}（Claude の判定 {kk[0]['claude_judgement']}、{len(kk)} 本）：人の判定 T {c['T']}・L {c['L']}・A {c['A']}"
                  f"、一致 {agree}/{len(kk)}（{100 * agree / len(kk):.0f}%）")
    t16 = [k for k in K if k["group"] == "T16"]
    md.append(f"\nClaude が T とした 16 本のうち、人も T としたのは {sum(H.get(k['id']) == 'T' for k in t16)} 本"
              f"（A は {sum(H.get(k['id']) == 'A' for k in t16)} 本）")
    (OUT / "summary_human32.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        summarize(sys.argv[2])
