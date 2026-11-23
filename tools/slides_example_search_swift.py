"""SwiftSketch の生成例（16 本）の差し替え候補：ControlSketch で学習（cond_ii）は外形が開いている・途切れているが、
提案手法で学習（cond_iii）は外形が閉じている画像（GPU なし、既存の出力だけ）。

外形が閉じているかの指標（画像を見る前に決めた）
    closed = |fill(dilate(ink, 4 px)) ∩ fg| / |fg|
    ink は最終評価の w5 の PNG（outputs/swiftsketch_eval/final/gen/<cond>/heldout/s0/<c>/<s>/n16_s0_w5.png、
    512、線の太さ 5.0。スライドと同じ）の暗い画素、fg は取り分けの npz の mask（512、同じ座標系。R_out と同じ）。
    4 px（評価の sigma と同じ）より狭い隙間はつながっているとみなし、穴を埋めた領域が物体のどれだけを覆うか。
    外形が閉じていれば 1 に近く、開いている・途切れていると埋まらずに小さくなる。

対象
    取り分け 600 枚（final/lists/heldout.txt）すべての値を all_600.csv に書く。
    ただし「提案手法（最適化）」の列に使える V2 の最適化（outputs/opt_compare/runs/T16_s0）は 600 枚のうち
    outputs/opt_compare/selection.txt の 120 枚にしかない（600 枚のほかの画像には V2 の最適化の出力がない）ので、
    候補はこの 120 枚から選ぶ。
基準
    1. closed(ii) < 0.5 かつ closed(iii) ≥ 0.8
    2. closed(iii) − closed(ii) の大きい順。cat 以外を先に並べ、cat はそのあと
    上位 12 枚を一覧にし、目で見て 5〜10 枚に絞る（README に目視の基準）。

出力（outputs/slides_example_search/swift/）
    all_600.csv, ranked_120.csv, shortlist.{png,html}（1 行 = 1 画像、入力 / 提案手法（最適化）/
    SwiftSketch（ControlSketch で学習）/ SwiftSketch（提案手法で学習）、seed 0、n = 16、各セルの下に closed・F4・Recognition）
    images/ に作業 B と同じ形式・ファイル名：<画像>_in.png、<画像>_{v2,ssii,ssiii}_n16.{png,svg}（1024 px）

Usage: python tools/slides_example_search_swift.py [sheet <名前> <画像> ...]
"""

import csv
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_example_search/swift"
FINAL = mk.FINAL
OPT = mk.OPT
HELDOUT = ROOT / "outputs/swiftsketch_data/heldout"
DILATE = 4.0
TH_II, TH_III = 0.5, 0.8
TOP = 12
COLUMNS = [("in", "入力"), ("v2", "提案手法（最適化）"), ("ssii", "SwiftSketch（ControlSketch で学習）"),
           ("ssiii", "SwiftSketch（提案手法で学習）")]


def closed(png, fg):
    ink = np.asarray(Image.open(png).convert("L"), dtype=float) / 255.0 < 0.5
    if ink.shape != fg.shape:
        raise SystemExit(f"{png}: {ink.shape} vs mask {fg.shape}")
    region = binary_fill_holes(distance_transform_edt(~ink) <= DILATE)
    return float((region & fg).sum() / fg.sum())


def gen_png(cond, c, s):
    return FINAL / f"gen/{cond}/heldout/s0/{c}/{s}/n16_s0_w5.png"


def v2_run(c, s):
    return OPT / f"runs/T16_s0/{c}/{s}/{s}_16_strokes_T16_s0"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics():
    per = {}
    for r in mk.rows_of(FINAL / "summary/per_image.csv"):
        if r["set"] == "heldout" and r["seed"] == "0" and r["width"] == "w5" and r["n"] == "16" \
                and r["method"] in ("cond_ii", "cond_iii"):
            per[(r["method"], r["sample"])] = r
    return per


def rank():
    OUT.mkdir(parents=True, exist_ok=True)
    per = metrics()
    opt120 = {Path(f).stem for _, f in (l.split() for l in (OPT / "selection.txt").read_text().splitlines() if l.strip())}
    rows = []
    for line in (FINAL / "lists/heldout.txt").read_text().splitlines():
        if not line.strip():
            continue
        c, f = line.split()
        s = Path(f).stem
        fg = np.load(HELDOUT / c / f, allow_pickle=True)["mask"] > 0
        row = {"image": s, "class": c, "in_opt120": int(s in opt120)}
        for cond, k in (("cond_ii", "ii"), ("cond_iii", "iii")):
            p = gen_png(cond, c, s)
            if Path(per[(cond, s)]["sketch"]) != p:
                raise SystemExit(f"{s}: per_image sketch {per[(cond, s)]['sketch']} != {p}")
            row.update({f"closed_{k}": round(closed(p, fg), 4), f"F4_{k}": round(float(per[(cond, s)]["F4"]), 4),
                        f"Recognition_{k}": round(float(per[(cond, s)]["Recognition"]), 4),
                        f"R_out_{k}": round(float(per[(cond, s)]["R_out"]), 4)})
        row["closed_iii_minus_ii"] = round(row["closed_iii"] - row["closed_ii"], 4)
        row["pass"] = int(row["closed_ii"] < TH_II and row["closed_iii"] >= TH_III)
        rows.append(row)
    write_csv(OUT / "all_600.csv", rows)
    ranked = sorted((r for r in rows if r["in_opt120"]),
                    key=lambda r: (-r["pass"], r["class"] == "cat", -r["closed_iii_minus_ii"], r["image"]))
    write_csv(OUT / "ranked_120.csv", ranked)
    n600 = sum(r["pass"] for r in rows)
    n120 = sum(r["pass"] for r in ranked)
    print(f"pass: 600 -> {n600}, 120 -> {n120} (non-cat {sum(r['pass'] and r['class'] != 'cat' for r in ranked)})")
    top = [r["image"] for r in ranked if r["pass"]][:TOP]
    (OUT / "summary.json").write_text(json.dumps({"pass_600": n600, "pass_120": n120, "shortlist": top,
                                                  "by_class_120": {c: sum(r["pass"] for r in ranked if r["class"] == c)
                                                                   for c in sorted({r["class"] for r in ranked})}},
                                                 indent=1, ensure_ascii=False))
    sheet("shortlist", top)


def sheet(name, images):
    d = OUT / "images"
    d.mkdir(parents=True, exist_ok=True)
    info = {r["image"]: r for r in mk.rows_of(OUT / "all_600.csv")}
    rows, sources = [], []
    for s in images:
        r = info[s]
        c = r["class"]
        run = v2_run(c, s)
        if not (d / f"{s}_in.png").exists():
            mk.input_png(run / "input.png", d / f"{s}_in.png")
            mk.svg_png((run / "final_svg.svg").read_text(), d / f"{s}_v2_n16.png", d / f"{s}_v2_n16.svg", f"{s} v2")
            for key, cond in (("ssii", "cond_ii"), ("ssiii", "cond_iii")):
                src = FINAL / f"gen/{cond}/heldout/s0/{c}/{s}/n16_s0.svg"
                mk.svg_png(mk.swift_to_512(src.read_text(), str(src)), d / f"{s}_{key}_n16.png",
                           d / f"{s}_{key}_n16.svg", f"{s} {key}")
        sources += [{"file": f"images/{s}_in.png", "source": mk.rel(run / "input.png")},
                    {"file": f"images/{s}_v2_n16.png", "source": mk.rel(run / "final_svg.svg")}]
        sources += [{"file": f"images/{s}_{k}_n16.png", "source": mk.rel(FINAL / f"gen/{cond}/heldout/s0/{c}/{s}/n16_s0.svg")
                     + "（512・太さ 5.0 に描き直し）"} for k, cond in (("ssii", "cond_ii"), ("ssiii", "cond_iii"))]
        caps = ["", "", f"closed {float(r['closed_ii']):.2f}\nF4 {float(r['F4_ii']):.3f}  Rec {float(r['Recognition_ii']):.3f}",
                f"closed {float(r['closed_iii']):.2f}\nF4 {float(r['F4_iii']):.3f}  Rec {float(r['Recognition_iii']):.3f}"]
        rows.append((s, [(d / (f"{s}_in.png" if k == "in" else f"{s}_{k}_n16.png"), cap) for (k, _), cap in zip(COLUMNS, caps)]))
    write_png(OUT / f"{name}.png", rows)
    write_html(OUT / f"{name}.html", name, rows)
    (OUT / f"{name}_sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    print(OUT / f"{name}.png")


def write_png(dest, rows, cell=360, cap=50, gap=10, label_w=170, head_h=44):
    w = label_w + len(COLUMNS) * (cell + gap) + gap
    h = head_h + len(rows) * (cell + cap + gap) + gap
    canvas = Image.new("RGB", (w, h), "white")
    dr = ImageDraw.Draw(canvas)
    f, fs = mk.font(18), mk.font(17)
    for j, (_, t) in enumerate(COLUMNS):
        x = label_w + gap + j * (cell + gap)
        dr.text((x + (cell - dr.textlength(t, font=f)) / 2, 12), t, fill="black", font=f)
    for i, (s, cells) in enumerate(rows):
        y = head_h + i * (cell + cap + gap)
        dr.text((8, y + cell / 2 - 12), s, fill="black", font=mk.font(20))
        for j, (p, c) in enumerate(cells):
            x = label_w + gap + j * (cell + gap)
            canvas.paste(Image.open(p).convert("RGB").resize((cell, cell), Image.LANCZOS), (x, y))
            dr.rectangle([x - 1, y - 1, x + cell, y + cell], outline="#BFBFBF", width=1)
            dr.multiline_text((x + 4, y + cell + 3), c, fill="black", font=fs, spacing=2)
    canvas.save(dest)


def write_html(dest, name, rows):
    e = html.escape
    out = ["<!doctype html><meta charset='utf-8'>", f"<title>{e(name)}</title>",
           "<style>body{font-family:sans-serif;background:#fff;color:#000;margin:16px}table{border-collapse:collapse}"
           "td,th{padding:6px;text-align:center;vertical-align:top;font-size:13px}"
           "img{width:280px;height:280px;border:1px solid #bbb;display:block}th{position:sticky;top:0;background:#fff}"
           ".c{white-space:pre-line;font-family:monospace}td.l{font-weight:bold;vertical-align:middle}</style>",
           "<table><tr><th></th>" + "".join(f"<th>{e(t)}</th>" for _, t in COLUMNS) + "</tr>"]
    for s, cells in rows:
        out.append(f"<tr><td class='l'>{e(s)}</td>" + "".join(
            f"<td><a href='images/{Path(p).name}'><img src='images/{Path(p).name}'></a><div class='c'>{e(c)}</div></td>"
            for p, c in cells) + "</tr>")
    out.append("</table>")
    dest.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "sheet":
        sheet(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) == 1:
        rank()
    else:
        raise SystemExit(__doc__)
