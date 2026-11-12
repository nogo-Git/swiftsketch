"""Figures for the Notion progress report of 11/13, chosen from existing outputs only (no
generation, no GPU). Per section: a sheet of candidates (HTML, images embedded) and the
final figure (PNG, white, ~1,500 px wide, Japanese headers in Noto Sans CJK).

    1  SwiftSketch: input + (i) / (ii) / (iii) / 参考 / 公開, hold-out 600, seed 0, n = 16, w5
       (outputs/swiftsketch_eval/final). Rule: |F4 (iii) - (ii) - its median over 600|,
       smallest first, one image per class; sheet 5, figure 3
    3  tangles judged T by the human (outputs/tangle_fix/analysis/blind_random20/human_check2:
       judge_check_filled.csv + KEY_check.csv): input / whole sketch (that stroke red) / zoom.
       Rule: per method the T strokes in the order of numpy default_rng(20261113), one per
       image and a new class first; sheet 4 + 4, figure 2 + 2 (V2 and ControlSketch alike)
    4  outputs/adaptive4_check: input / V2 / V2 + 適応. Rule: |P4 (適応 - V2) - median|, smallest
       first, one per class; sheet 5, figure 3; plus the house_15 row of the existing
       summary/house_border.png (the bottom line stays in both)
    5  outputs/ablation_v2, n = 16: input / 初期配置のみ / SDS なし / 位置項のみ / 被覆項のみ / V2.
       Rule: per image the differences to V2 of F4 and R_out for the 4 conditions, each scaled
       by its spread (IQR) after taking off its median; the smallest sum of absolute values
       first, one per class; sheet 5, figure 3

Writes outputs/notion_figs_1113/{s1,s3,s4,s5}_{sheet.html,figure.png,choice.csv}.

Usage: python tools/notion_figs_1113.py
"""

import base64
import csv
import io
import statistics as st
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "outputs/notion_figs_1113"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WIDTH = 1500
GAP = 8


def font(size):
    return ImageFont.truetype(FONT, size, index=0)  # index 0: Japanese (JP)


def fit(im, side):
    """im on a white square of side x side, aspect kept"""
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    im = Image.alpha_composite(bg, im).convert("RGB")
    s = side / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (side, side), "white")
    out.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return out


def grid(headers, rows, captions, width=WIDTH):
    """rows: lists of PIL images (one per header); captions: one line under each row"""
    cols = len(headers)
    side = (width - GAP * (cols + 1)) // cols
    hh = 44
    ch = 6 + 27 * max(c.count("\n") + 1 for c in captions)
    height = hh + len(rows) * (side + ch + GAP) + GAP
    page = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(page)
    f_head, f_cap = font(24), font(19)
    for j, h in enumerate(headers):
        x = GAP + j * (side + GAP)
        w = d.textlength(h, font=f_head)
        d.text((x + (side - w) / 2, 8), h, fill=(0, 0, 0), font=f_head)
    for i, (row, cap) in enumerate(zip(rows, captions)):
        y = hh + i * (side + ch + GAP)
        for j, im in enumerate(row):
            x = GAP + j * (side + GAP)
            page.paste(fit(im, side), (x, y))
            d.rectangle((x, y, x + side - 1, y + side - 1), outline=(200, 200, 200))
        for q, line in enumerate(cap.split("\n")):
            d.text((GAP, y + side + 4 + 27 * q), line, fill=(60, 60, 60), font=f_cap)
    return page


def b64(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def sheet(path, title, rule, im, notes=()):
    extra = "".join(f"<p>{n}</p>" for n in notes)
    path.write_text(f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:'Noto Sans CJK JP',sans-serif;background:#fff;color:#111;margin:16px;max-width:1540px}}
img{{max-width:100%;border:1px solid #ddd}}p{{line-height:1.6}}</style></head><body>
<h1>{title}</h1><p>{rule}</p>{extra}<img src="data:image/png;base64,{b64(im)}"></body></html>
""", encoding="utf-8")


def write_choice(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def by_class_first(order, cls_of, k):
    """the first k of order with a class not yet taken"""
    out, seen = [], set()
    for x in order:
        if cls_of(x) not in seen:
            out.append(x)
            seen.add(cls_of(x))
        if len(out) == k:
            break
    return out


# 1 ------------------------------------------------------------------------------------------
S1_METHODS = (("cond_i", "(i)"), ("cond_ii", "(ii)"), ("cond_iii", "(iii)"), ("cond_ref", "参考"), ("public", "公開"))


def s1():
    rows = {}
    with (REPO / "outputs/swiftsketch_eval/final/summary/per_image.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["set"], r["seed"], r["n"], r["width"]) == ("heldout", "0", "16", "w5"):
                rows[(r["method"], r["sample"])] = r
    samples = sorted({(r["class"], s) for (m, s), r in rows.items() if m == "cond_iii"})
    diff = {s: float(rows[("cond_iii", s)]["F4"]) - float(rows[("cond_ii", s)]["F4"]) for _, s in samples}
    med = st.median(diff.values())
    cls = dict((s, c) for c, s in samples)
    order = sorted(diff, key=lambda s: (abs(diff[s] - med), s))
    pick = by_class_first(order, cls.get, 5)

    def row(s):
        npz = np.load(REPO / f"outputs/swiftsketch_data/heldout/{cls[s]}/{s}.npz", allow_pickle=True)
        inp = Image.open(io.BytesIO(npz["image"].tobytes()))
        return [inp] + [Image.open(rows[(m, s)]["sketch"]) for m, _ in S1_METHODS]

    def cap(s):
        f4 = "  ".join(f"{n} {float(rows[(m, s)]['F4']):.2f}" for m, n in S1_METHODS)
        return f"{s}　F4：{f4}　（(iii) − (ii) {diff[s]:+.3f}、600 枚の中央値 {med:+.3f}）"

    headers = ["入力"] + [n for _, n in S1_METHODS]
    rule = (f"取り分け 600 枚・乱数 0・n = 16・太さ 5.0。F4 の (iii) − (ii) が 600 枚の中央値（{med:+.3f}）に近い順に、"
            "クラスが重ならないように選びました。")
    cand = grid(headers, [row(s) for s in pick], [cap(s) for s in pick])
    sheet(OUT / "s1_sheet.html", "1 節：SwiftSketch の評価（候補）", rule, cand)
    grid(headers, [row(s) for s in pick[:3]], [cap(s) for s in pick[:3]]).save(OUT / "s1_figure.png")
    write_choice(OUT / "s1_choice.csv", [{"rank": i + 1, "class": cls[s], "sample": s, "F4_iii_minus_ii": diff[s],
                                          "median": med, "in_figure": int(i < 3)} for i, s in enumerate(pick)])
    return pick[:3], med


# 3 ------------------------------------------------------------------------------------------
def s3():
    import tangle_fix_random20 as R
    from tangle_common import sample_bezier

    base = REPO / "outputs/tangle_fix/analysis/blind_random20/human_check2"
    judge = {r["id"]: r for r in csv.DictReader((base / "judge_check_filled.csv").open(encoding="utf-8"))}
    keys = [k for k in csv.DictReader((base / "KEY_check.csv").open(encoding="utf-8")) if judge[k["id"]]["judgement"] == "T"]
    rng = np.random.default_rng(20261113)
    picks = {}
    for m in ("v2", "cs"):
        pool = sorted((k for k in keys if k["method"] == m), key=lambda k: k["id"])
        order = [pool[i] for i in rng.permutation(len(pool))]
        out, seen_img, seen_cls = [], set(), set()
        for prefer_new in (True, False):
            for k in order:
                if len(out) == 4 or k["sample"] in seen_img or (prefer_new and k["cls"] in seen_cls):
                    continue
                out.append(k)
                seen_img.add(k["sample"])
                seen_cls.add(k["cls"])
        picks[m] = out

    def row(k):
        cps, _, _, _, img = R.strokes(k["cls"], k["sample"])
        cp = cps[k["method"]]
        allp = sample_bezier(cp, 128)
        idx = int(k["stroke"])
        def draw(scale, w_other, w_red):
            sk = Image.new("RGB", (img.width * scale, img.height * scale), "white")
            d = ImageDraw.Draw(sk)
            for j, p in enumerate(allp):
                if j != idx:
                    d.line([tuple(q * scale) for q in p], fill=(0, 0, 0), width=w_other, joint="curve")
            d.line([tuple(q * scale) for q in allp[idx]], fill=(225, 25, 25), width=w_red, joint="curve")
            return sk

        x0, y0 = allp[idx].min(0)
        x1, y1 = allp[idx].max(0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 48.0) * 0.75
        z = 4  # the zoom drawn at 4x, with lines a little thinner than the whole view
        box = tuple(int(round(v * z)) for v in (cx - half, cy - half, cx + half, cy + half))
        zoom = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
        zoom.paste(draw(z, 7, 12).crop(box), (0, 0))
        return [img, draw(1, 4, 7), zoom]

    name = {"v2": "V2", "cs": "ControlSketch"}

    def cap(k):
        return f"{name[k['method']]}　{k['sample']}（{k['cls']}）　線 {k['stroke']}　人の確認：T（{k['id']}）"

    headers = ["入力", "スケッチ全体（赤がその線）", "拡大"]
    rule = ("人の確認（human_check2、120 本）で T（絡まり）と判定された線から、V2 と ControlSketch を同じ数ずつ選びました。"
            "選び方は手法ごとに乱数 20261113 で並べ、1 画像 1 本、まだ出ていないクラスを優先。"
            f"人が T とした線は V2 {sum(k['method'] == 'v2' for k in keys)} 本、ControlSketch {sum(k['method'] == 'cs' for k in keys)} 本"
            "（確認の標本からの数で、手法ごとの本当の割合ではありません）。")
    allrows = picks["v2"] + picks["cs"]
    cand = grid(headers, [row(k) for k in allrows], [cap(k) for k in allrows])
    sheet(OUT / "s3_sheet.html", "3 節：線が隣の部位に絡まる問題（候補）", rule, cand,
          ["補正後の本物の絡まりは V2 3.05 本/画像、ControlSketch 3.01 本/画像（差 +0.04、95% 区間 −1.30〜+1.43、"
           "human_check2/results_check2.md）。"])
    fig = picks["v2"][:2] + picks["cs"][:2]
    grid(headers, [row(k) for k in fig], [cap(k) for k in fig]).save(OUT / "s3_figure.png")
    write_choice(OUT / "s3_choice.csv", [{"method": k["method"], "id": k["id"], "class": k["cls"], "sample": k["sample"],
                                          "stroke": k["stroke"], "claude": k["claude"], "in_figure": int(k in fig)}
                                         for k in allrows])
    return fig


# 4 ------------------------------------------------------------------------------------------
def s4():
    rows = list(csv.DictReader((REPO / "outputs/adaptive4_check/summary/per_image.csv").open()))
    diff = {r["image"]: float(r["P4_A4V2"]) - float(r["P4_V2"]) for r in rows}
    cls = {r["image"]: r["class"] for r in rows}
    med = st.median(diff.values())
    order = sorted(diff, key=lambda s: (abs(diff[s] - med), s))
    pick = by_class_first([s for s in order if cls[s] != "house"], cls.get, 5)
    r_of = {r["image"]: r for r in rows}

    def run(tag, root, s):
        return REPO / root / tag / cls[s] / s / f"{s}_16_strokes_{tag}"

    def row(s):
        v2 = run("V2_n16_s0", "outputs/main_v2/runs", s)
        a4 = run("A4V2_n16_s0", "outputs/adaptive4_check/runs", s)
        return [Image.open(a4 / "input.png"), Image.open(v2 / "final_sketch.png"), Image.open(a4 / "final_sketch.png")]

    def cap(s):
        r = r_of[s]
        return (f"{s}　P4 {float(r['P4_V2']):.3f} → {float(r['P4_A4V2']):.3f}（{diff[s]:+.3f}、50 枚の中央値 {med:+.3f}）　"
                f"F4 {float(r['F4_V2']):.3f} → {float(r['F4_A4V2']):.3f}")

    headers = ["入力", "V2", "V2＋適応"]
    rule = (f"評価画像 50 枚・n = 16・乱数 0。P4 の（V2＋適応 − V2）が 50 枚の中央値（{med:+.3f}）に近い順に、"
            "クラスが重ならないように選びました（house は下の別の図）。")
    cand = grid(headers, [row(s) for s in pick], [cap(s) for s in pick])
    # the house_15 row of the existing figure (3 rows of equal height, 3 columns of 256)
    hb = Image.open(REPO / "outputs/adaptive4_check/summary/house_border.png").convert("RGB")
    h = hb.height / 3
    top = round(h) + 26  # below the row label
    house = [hb.crop((j * 256, top, (j + 1) * 256, round(2 * h))) for j in range(3)]
    hcap = "house_15（既存の house_border.png の 2 行目）：下の縁の横線は V2 にも V2＋適応にも残る"
    house_fig = grid(headers, [house], [hcap])
    sheet(OUT / "s4_sheet.html", "4 節：位置項の適応分割（候補）", rule, cand,
          ["house の例（既存の outputs/adaptive4_check/summary/house_border.png から 1 行）："])
    with (OUT / "s4_sheet.html").open("a", encoding="utf-8") as f:
        f.write(f'<img src="data:image/png;base64,{b64(house_fig)}">\n')
    top3 = grid(headers, [row(s) for s in pick[:3]] + [house], [cap(s) for s in pick[:3]] + [hcap])
    top3.save(OUT / "s4_figure.png")
    write_choice(OUT / "s4_choice.csv", [{"rank": i + 1, "class": cls[s], "image": s, "P4_diff": diff[s], "median": med,
                                          "in_figure": int(i < 3)} for i, s in enumerate(pick)])
    return pick[:3], med


# 5 ------------------------------------------------------------------------------------------
S5 = (("InitOnly", "初期配置のみ"), ("NoSDS", "SDS なし"), ("PosOnly", "位置項のみ"), ("CovOnly", "被覆項のみ"), ("V2", "新しい手法（V2）"))


def s5():
    rows = {}
    for r in csv.DictReader((REPO / "outputs/ablation_v2/summary/per_image.csv").open()):
        rows[(r["condition"], r["image"])] = r
    images = sorted({i for c, i in rows if c == "V2"})
    cls = {i: rows[("V2", i)]["class"] for i in images}
    score = {i: 0.0 for i in images}
    for c, _ in S5[:4]:
        for metric in ("F4", "R_out"):
            d = {i: float(rows[(c, i)][metric]) - float(rows[("V2", i)][metric]) for i in images}
            q1, med, q3 = np.percentile(list(d.values()), [25, 50, 75])
            for i in images:
                score[i] += abs(d[i] - med) / max(q3 - q1, 1e-6)
    order = sorted(images, key=lambda i: (score[i], i))
    pick = by_class_first(order, cls.get, 5)

    def row(i):
        v2 = Path(rows[("V2", i)]["sketch"])
        return [Image.open(v2.parent / "input.png")] + [Image.open(rows[(c, i)]["sketch"]) for c, _ in S5]

    def cap(i):
        lines = []
        for metric, label in (("F4", "F4"), ("R_out", "外形の再現率"), ("Recognition", "Recognition")):
            lines.append(f"{label}：" + "  ".join(f"{n.split('（')[0]} {float(rows[(c, i)][metric]):.2f}" for c, n in S5))
        return "\n".join([f"{i}　{lines[0]}"] + [f"　　{line}" for line in lines[1:]])

    headers = ["入力"] + [n for _, n in S5]
    rule = ("評価画像 50 枚・n = 16・乱数 0。4 つの条件それぞれの V2 との差（F4 と外形の再現率）が、"
            "50 枚の中央値に近い画像（中央値からのずれを四分位範囲で割って足した値が小さい順）を、クラスが重ならないように選びました。")
    cand = grid(headers, [row(i) for i in pick], [cap(i) for i in pick])
    sheet(OUT / "s5_sheet.html", "5 節：Ablation（候補）", rule, cand)
    grid(headers, [row(i) for i in pick[:3]], [cap(i) for i in pick[:3]]).save(OUT / "s5_figure.png")
    write_choice(OUT / "s5_choice.csv", [{"rank": k + 1, "class": cls[i], "image": i, "score": score[i],
                                          "in_figure": int(k < 3)} for k, i in enumerate(pick)])
    return pick[:3]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("s1", s1())
    print("s3", [(k["method"], k["sample"], k["stroke"]) for k in s3()])
    print("s4", s4())
    print("s5", s5())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
