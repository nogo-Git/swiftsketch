"""研究会のスライド用の画像（outputs/slides_kenkyukai/）。GPU は使わない（SVG の描画と合成だけ）。

既存の出力（SVG）だけを使い、最適化・学習は回さない。乱数はすべて seed 0。

描き方
    SVG は 512 x 512 のキャンバス、白背景、線の太さは SVG の値のまま（最適化の出力は 5.0）。
    SwiftSketch の出力（224 のキャンバス、太さ 2.0）は、評価（tools/swiftsketch_final_eval.py の
    *_w5）と同じく 512・太さ 5.0 に描き直す。座標を 512/224 倍した 512 のキャンバスの SVG を
    書き、それを描画する。
    PNG は 1024 x 1024（2 倍、cairosvg）。入力画像は最適化の run の input.png（512、背景を白に
    した正規化済みのもの）を Lanczos で 1024 に拡大する。

作業 A（提案手法を V2 に差し替え）
    画像：horse_14, airplane_0（fig:qualitative）、まとめ teapot_0, airplane_0, fish_10, flower_5、
    予備 elephant_3, rabbit_1。n = 16, 24, 32。
    ControlSketch：主表の run（outputs/analysis/v2_kmeans_p4_eval_inputs/KM_n<n>_s0.csv）
    D0b：原稿の版（outputs/analysis/v2_d0b_s0_eval_inputs/D0b_n<n>_s0.csv）
    V2：outputs/main_v2/analysis/V2_n<n>_s0_eval_inputs/V2_n<n>_s0.csv
    どれも評価に使った final_sketch.png と同じ run の final_svg.svg。
    予備の候補（alt）：主表の n = 16・seed 0 の F4 の差（V2 − ControlSketch）の大きい順に、
    クラスが重ならないように 5 枚。

作業 B（SwiftSketch）
    outputs/opt_compare/selection.txt の 120 枚のうち lion, bird, cat。
    典型例：各クラスで、(iii) の n = 16・seed 0 の F4（太さ 5.0、最終評価の per_image.csv）が
    20 枚の中央値に最も近い 1 枚。
    限界の例（lion）：(iii) の n = 16・seed 0 の目（eyes）の再現率が 0 で、(ii) では 0 より大きい
    画像（典型例は除く）。複数あれば (iii) の F4 が中央値に最も近いもの。
    最適化：ControlSketch（npz の svg_<n>s、最終評価の opt/CS と同じ）、V2（opt_compare の T<n>_s0）。
    SwiftSketch：(ii) cond_ii、(iii) cond_iii（final.json：10K のチェックポイントと学習し直した
    精製ネットワーク）の heldout/s0。

Usage: python tools/make_slides_kenkyukai.py {select,a,alt,b,all}
"""

import csv
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai"
ANALYSIS = ROOT / "outputs/analysis"
MAIN = ROOT / "outputs/main_v2"
OPT = ROOT / "outputs/opt_compare"
FINAL = ROOT / "outputs/swiftsketch_eval/final"
RECALL = ROOT / "outputs/swiftsketch_eval/element_recall/recall.csv"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PX = 1024
NS = (16, 24, 32)

A_IMAGES = {  # 画像: 用途
    "horse_14": "研究目的・定性評価",
    "airplane_0": "研究目的・定性評価／まとめ",
    "teapot_0": "まとめ",
    "fish_10": "まとめ",
    "flower_5": "まとめ",
    "elephant_3": "予備",
    "rabbit_1": "予備",
}
A_METHODS = {  # key: (列の名前, eval inputs CSV)
    "cs": ("ControlSketch", lambda n: ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s0.csv"),
    "d0b": ("D0b（原稿の版）", lambda n: ANALYSIS / f"v2_d0b_s0_eval_inputs/D0b_n{n}_s0.csv"),
    "v2": ("V2", lambda n: MAIN / f"analysis/V2_n{n}_s0_eval_inputs/V2_n{n}_s0.csv"),
}
A_COLUMNS = [("in", None), ("cs", 32), ("cs", 16), ("d0b", 32), ("d0b", 16), ("v2", 32), ("v2", 16)]
B_CLASSES = ("lion", "bird", "cat")
B_COLUMNS = [("in", "入力"), ("cs", "ControlSketch"), ("v2", "V2"),
             ("ssii", "SwiftSketch (ii)"), ("ssiii", "SwiftSketch (iii)")]


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


# ---------- 描画 ----------

def check_512(text, where):
    if not re.search(r'<svg[^>]*width="512"[^>]*height="512"', text):
        raise SystemExit(f"{where}: not a 512 x 512 canvas")
    widths = set(re.findall(r'stroke-width="([0-9.]+)"', text))
    if widths != {"5.0"}:
        raise SystemExit(f"{where}: stroke widths {widths}")


def svg_png(text, dest_png, dest_svg, where):
    check_512(text, where)
    dest_svg.write_text(text)
    tmp = dest_png.with_suffix(".tmp")
    tmp.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=PX, output_height=PX,
                                     background_color="white"))
    tmp.replace(dest_png)


def input_png(src, dest):
    im = Image.open(src).convert("RGB")
    if im.size != (512, 512):
        raise SystemExit(f"{src}: {im.size}")
    im.resize((PX, PX), Image.LANCZOS).save(dest)


def swift_to_512(text, where):
    """224 のキャンバス・太さ 2.0 の SVG を、座標を 512/224 倍した 512・太さ 5.0 の SVG に。"""
    if 'width="224"' not in text or set(re.findall(r'stroke-width="([0-9.]+)"', text)) != {"2.0"}:
        raise SystemExit(f"{where}: not a 224 canvas with stroke-width 2.0")
    s = 512 / 224

    def scale_d(m):
        nums = re.sub(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", lambda x: repr(float(x.group()) * s), m.group(1))
        return f'd="{nums}"'

    if re.search(r"transform=|viewBox", text):
        raise SystemExit(f"{where}: unexpected transform/viewBox")
    text = re.sub(r'd="([^"]*)"', scale_d, text)
    text = text.replace('width="224" height="224"', 'width="512" height="512"')
    return text.replace('stroke-width="2.0"', 'stroke-width="5.0"')


# ---------- 一覧 ----------

def font(size):
    return ImageFont.truetype(FONT, size)


def sheet(rows, headers, dest, cell=512, gap=12, label_w=260, head_h=70):
    """rows: [(行の名前, [PNG のパス])]。各セルに薄い灰色の枠を付ける。"""
    cols = len(headers)
    w = label_w + cols * cell + (cols + 1) * gap
    h = head_h + len(rows) * (cell + gap) + gap
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)
    f = font(34)
    for j, text in enumerate(headers):
        x = label_w + gap + j * (cell + gap)
        tw = d.textlength(text, font=f)
        d.text((x + (cell - tw) / 2, 16), text, fill="black", font=f)
    for i, (name, paths) in enumerate(rows):
        y = head_h + i * (cell + gap)
        d.text((12, y + cell / 2 - 20), name, fill="black", font=f)
        for j, p in enumerate(paths):
            x = label_w + gap + j * (cell + gap)
            canvas.paste(Image.open(p).convert("RGB").resize((cell, cell), Image.LANCZOS), (x, y))
            d.rectangle([x - 1, y - 1, x + cell, y + cell], outline="#BFBFBF", width=2)
    canvas.save(dest)


# ---------- 作業 A ----------

def make_a(images, out_dir, sheet_name, labels=None):
    runs, inputs = a_sources_for(images)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = []
    for image in images:
        input_png(inputs[image], out_dir / f"{image}_in.png")
        record.append({"image": image, "file": f"{image}_in.png", "source": rel(inputs[image])})
        for key in A_METHODS:
            for n in NS:
                run, _ = runs[(image, key, n)]
                stem = f"{image}_{key}_n{n}"
                svg_png((run / "final_svg.svg").read_text(), out_dir / f"{stem}.png", out_dir / f"{stem}.svg",
                        f"{image} {key} n{n}")
                record.append({"image": image, "file": f"{stem}.png", "source": rel(run / "final_svg.svg")})
    headers = ["入力", "CS n32", "CS n16", "D0b n32", "D0b n16", "V2 n32", "V2 n16"]
    rows = [((labels or {}).get(image, image),
             [out_dir / (f"{image}_in.png" if k == "in" else f"{image}_{k}_n{n}.png") for k, n in A_COLUMNS])
            for image in images]
    sheet(rows, headers, OUT / sheet_name)
    return record


def a_sources_for(images):
    runs, inputs = {}, {}
    for key, (_, csv_of) in A_METHODS.items():
        for n in NS:
            for r in rows_of(csv_of(n)):
                runs[(r["sample_id"], key, n)] = (Path(r["sketch_image"]).parent, r["class_name"])
    for image in images:
        ds = {md5(runs[(image, k, n)][0] / "input.png") for k in A_METHODS for n in NS}
        if len(ds) != 1:
            raise SystemExit(f"{image}: input.png differs between runs")
        inputs[image] = runs[(image, "v2", 16)][0] / "input.png"
    return runs, inputs


def alt_candidates():
    """主表の n = 16・seed 0 の F4 の差（V2 − ControlSketch）の大きい順、クラスが重ならない 5 枚。"""
    def f4(prf, tag):
        return {r["sample_id"]: float(r["f_score"]) for r in rows_of(prf)
                if r["condition"] == tag and float(r["sigma"]) == 4.0}
    v2 = f4(MAIN / "analysis/V2_n16_s0_edge_prf.csv", "V2_n16_s0")
    cs = f4(ANALYSIS / "v2_kmeans_p4_edge_prf.csv", "KM_n16_s0")
    if len(v2) != 50 or set(v2) != set(cs):
        raise SystemExit(f"F4: {len(v2)} / {len(cs)} images")
    ranked = sorted(v2, key=lambda s: -(v2[s] - cs[s]))
    picks, seen = [], set()
    for s in ranked:
        c = s.rsplit("_", 1)[0]
        if c not in seen:
            seen.add(c)
            picks.append({"image": s, "F4_V2": v2[s], "F4_CS": cs[s], "diff": v2[s] - cs[s]})
        if len(picks) == 5:
            break
    return picks


# ---------- 作業 B ----------

def b_select():
    sel = [line.split() for line in (OPT / "selection.txt").read_text().splitlines() if line.strip()]
    per = {}
    for r in rows_of(FINAL / "summary/per_image.csv"):
        if r["set"] == "heldout" and r["seed"] == "0" and r["width"] == "w5" and r["method"] in ("cond_ii", "cond_iii"):
            per[(r["method"], r["sample"], int(r["n"]))] = r
    eyes = {}
    for r in rows_of(RECALL):
        if r["element"] == "eyes" and r["seed"] == "0" and r["method"] in ("cond_ii", "cond_iii"):
            eyes[(r["method"], r["sample"], int(r["n"]))] = float(r["recall"])
    out = {"criteria": {
        "typical": "各クラスの 20 枚のうち、(iii) の n = 16・seed 0 の F4（太さ 5.0）が中央値に最も近い 1 枚",
        "limit": "lion で、(iii) の n = 16・seed 0 の目の再現率が 0、(ii) では 0 より大きい画像（典型例を除く）。"
                 "複数あれば (iii) の F4 が中央値に最も近いもの"}, "classes": {}}
    picks = []
    for c in B_CLASSES:
        samples = [Path(f).stem for cc, f in sel if cc == c]
        if len(samples) != 20:
            raise SystemExit(f"{c}: {len(samples)} images")
        f4 = {s: float(per[("cond_iii", s, 16)]["F4"]) for s in samples}
        med = st.median(f4.values())
        typical = min(samples, key=lambda s: (abs(f4[s] - med), s))
        info = {"median_F4_iii_n16": med, "typical": typical, "typical_F4": f4[typical],
                "F4_iii_n16": dict(sorted(f4.items(), key=lambda kv: kv[1]))}
        picks.append((c, typical, "典型例"))
        if c == "lion":
            cands = [s for s in samples if s != typical and eyes.get(("cond_iii", s, 16)) == 0.0
                     and eyes.get(("cond_ii", s, 16), 0.0) > 0]
            info["limit_candidates"] = {s: {"F4_iii": f4[s], "eyes_ii": eyes[("cond_ii", s, 16)]} for s in cands}
            if cands:
                limit = min(cands, key=lambda s: (abs(f4[s] - med), s))
                info["limit"] = limit
                picks.append((c, limit, "限界の例"))
        out["classes"][c] = info
    table = []
    for c, s, kind in picks:
        row = {"class": c, "image": s, "kind": kind}
        for m, short in (("cond_ii", "ii"), ("cond_iii", "iii")):
            for n in (16, 32):
                r = per[(m, s, n)]
                row[f"{short}_n{n}"] = {"F4": float(r["F4"]), "Recognition": float(r["Recognition"]),
                                        "R_out": float(r["R_out"]), "eyes": eyes.get((m, s, n))}
        table.append(row)
    out["picks"] = table
    return out


def make_b(sel):
    out_dir = OUT / "B"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = []
    for row in sel["picks"]:
        c, s = row["class"], row["image"]
        v2run = {n: OPT / f"runs/T{n}_s0/{c}/{s}/{s}_{n}_strokes_T{n}_s0" for n in (16, 32)}
        src_in = v2run[16] / "input.png"
        if md5(src_in) != md5(v2run[32] / "input.png"):
            raise SystemExit(f"{s}: input.png differs between n")
        input_png(src_in, out_dir / f"{s}_in.png")
        record.append({"image": s, "file": f"B/{s}_in.png", "source": rel(src_in)})
        with np.load(OPT / "inputs" / c / f"{s}.npz", allow_pickle=True) as d:
            cs_svg = {n: str(d[f"svg_{n}s"]) for n in (16, 32)}
            mask = d["mask"] > 0
        inp = np.asarray(Image.open(src_in).convert("L"))
        if not (inp[~mask] >= 250).all():
            raise SystemExit(f"{s}: input.png is not white outside the npz mask")
        for n in (16, 32):
            for key, text, src in (
                    ("cs", cs_svg[n], f"{rel(OPT / 'inputs' / c / (s + '.npz'))} の svg_{n}s"),
                    ("v2", (v2run[n] / "final_svg.svg").read_text(), rel(v2run[n] / "final_svg.svg"))):
                svg_png(text, out_dir / f"{s}_{key}_n{n}.png", out_dir / f"{s}_{key}_n{n}.svg", f"{s} {key} n{n}")
                record.append({"image": s, "file": f"B/{s}_{key}_n{n}.png", "source": src})
            for key, m in (("ssii", "cond_ii"), ("ssiii", "cond_iii")):
                src = FINAL / f"gen/{m}/heldout/s0/{c}/{s}/n{n}_s0.svg"
                svg_png(swift_to_512(src.read_text(), str(src)), out_dir / f"{s}_{key}_n{n}.png",
                        out_dir / f"{s}_{key}_n{n}.svg", f"{s} {key} n{n}")
                record.append({"image": s, "file": f"B/{s}_{key}_n{n}.png",
                               "source": rel(src) + "（512・太さ 5.0 に描き直し）"})
                # 評価の w5 の PNG と同じ絵か（描画の違いだけ）
                ref = np.asarray(Image.open(src.with_name(f"n{n}_s0_w5.png")).convert("L"), dtype=float)
                mine = np.asarray(Image.open(out_dir / f"{s}_{key}_n{n}.png").convert("L")
                                  .resize((512, 512), Image.LANCZOS), dtype=float)
                record[-1]["mean_abs_diff_vs_eval_w5"] = float(np.abs(ref - mine).mean())
    for n in (16, 32):
        rows = [(f"{r['image']}" + ("\n(限界)" if r["kind"] == "限界の例" else ""),
                 [out_dir / (f"{r['image']}_in.png" if k == "in" else f"{r['image']}_{k}_n{n}.png")
                  for k, _ in B_COLUMNS]) for r in sel["picks"]]
        sheet(rows, [h for _, h in B_COLUMNS], OUT / f"compare_B_n{n}.png", label_w=300)
    return record


def main(what):
    OUT.mkdir(parents=True, exist_ok=True)
    if what in ("select", "all"):
        sel = {"alt_candidates_A": alt_candidates(), "B": b_select()}
        (OUT / "selection.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(sel["alt_candidates_A"], indent=1), json.dumps(sel["B"]["picks"], indent=1, ensure_ascii=False))
    sel = json.loads((OUT / "selection.json").read_text())
    if what in ("a", "all"):
        rec = make_a(list(A_IMAGES), OUT / "A", "compare_A.png")
        (OUT / "sources_A.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    if what == "alt":
        images = [c["image"] for c in sel["alt_candidates_A"]]
        rec = make_a(images, OUT / "A_alt", "compare_A_alt.png")
        (OUT / "sources_A_alt.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    if what in ("b", "all"):
        rec = make_b(sel["B"])
        (OUT / "sources_B.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
