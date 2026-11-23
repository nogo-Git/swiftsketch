"""「研究目的」のページの例（飛行機）を差し替える候補を探す一覧と、選んだ絵の書き出し（GPU なし、既存の出力だけ）。

元（どれも評価に使った final_sketch.png と同じ run の final_svg.svg、512 のキャンバス・線の太さ 5.0）
    ControlSketch（主表）：outputs/analysis/v2_kmeans_p4_eval_inputs/KM_n<n>_s<seed>.csv
    V2：outputs/main_v2/analysis/V2_n<n>_s<seed>_eval_inputs/V2_n<n>_s<seed>.csv
    F4：outputs/analysis/v2_kmeans_p4_edge_prf.csv、outputs/main_v2/analysis/V2_n<n>_s<seed>_edge_prf.csv（sigma 4）
    Recognition：outputs/analysis/v2_kmeans_p4_eval/KM_n<n>_s<seed>_scores.csv、
                 outputs/main_v2/analysis/V2_n<n>_s<seed>_eval/V2_n<n>_s<seed>_scores.csv の recognition_score

使い方
    python tools/slides_example_search.py rank
        50 枚 × 部位 × seed 0〜2 の部位の再現率（tools/slides_candidates_example.py と同じ方法：
        part_recall_c2 の参照輪郭、細線化したスケッチの 4 px 以内）と、V2 n16 の (a')_turn（11/5 の turn 版）を
        rank/per_seed.csv に、seed 平均を rank/per_part.csv に書く。目で見る前の絞り込み（shortlist）：
        飛行機以外で、seed 平均の CS n32 − CS n16 ≥ 0.2、V2 n16 − CS n16 ≥ 0.2、V2 n16 の (a')_turn の
        seed 平均 ≤ 1 を満たす（画像, 部位）を、V2 n16 − CS n16 の大きい順に、1 画像 1 部位で並べる。
    python tools/slides_example_search.py sheet <名前> <画像> [<画像>:<部位> ...]
        <名前>.html と <名前>.png：1 行 = 1 画像、列 = 入力 / CS 32 本 s0〜2 / CS 16 本 s0〜2 / V2 16 本 s0〜2、
        各スケッチの下に F4 と Recognition（部位を付けたときはその部位の再現率も）。
    python tools/slides_example_search.py export <画像>:<cs|v2>:<n>:<seed> ...
        export/ に 1024 px・白背景・線の太さは SVG のまま（主表と同じ 5.0）の PNG と元の SVG、
        入力は export/<画像>_in.png（input.png を Lanczos で 1024 に）。既にあるファイルは上書きしない。

出力：outputs/slides_example_search/
"""

import csv
import html
import json
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_example_search"
ANALYSIS = ROOT / "outputs/analysis"
MAIN = ROOT / "outputs/main_v2"
SEEDS = (0, 1, 2)
COLS = [("cs", 32), ("cs", 16), ("v2", 16)]
NAMES = {"cs": "ControlSketch", "v2": "V2"}
T1, T2, T3 = 0.2, 0.2, 1.0
CELL, CAP = 256, 46


def eval_csv(key, n, s):
    return (ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s{s}.csv" if key == "cs"
            else MAIN / f"analysis/V2_n{n}_s{s}_eval_inputs/V2_n{n}_s{s}.csv")


def runs_of(key, n, s):
    return {r["sample_id"]: r for r in mk.rows_of(eval_csv(key, n, s))}


def f4_of(key, n, s):
    tag = f"{'KM' if key == 'cs' else 'V2'}_n{n}_s{s}"
    path = ANALYSIS / "v2_kmeans_p4_edge_prf.csv" if key == "cs" else MAIN / f"analysis/{tag}_edge_prf.csv"
    return {r["sample_id"]: float(r["f_score"]) for r in mk.rows_of(path)
            if r["condition"] == tag and float(r["sigma"]) == 4.0}


def rec_of(key, n, s):
    tag = f"{'KM' if key == 'cs' else 'V2'}_n{n}_s{s}"
    path = (ANALYSIS / f"v2_kmeans_p4_eval/{tag}_scores.csv" if key == "cs"
            else MAIN / f"analysis/{tag}_eval/{tag}_scores.csv")
    return {r["sample_id"]: float(r["recognition_score"]) for r in mk.rows_of(path)}


def tile(svg, dest):
    text = svg.read_text()
    mk.check_512(text, str(svg))
    if not dest.exists():
        dest.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                          background_color="white"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------- rank ----------

def rank():
    import slides_candidates_example as ce
    (OUT / "rank").mkdir(parents=True, exist_ok=True)
    runs = {(k, n, s): runs_of(k, n, s) for k, n in COLS for s in SEEDS}
    images = sorted(runs[("v2", 16, 0)])
    per_seed = []
    for i in images:
        cls = runs[("v2", 16, 0)][i]["class_name"]
        _, contours, same32 = ce.masks_and_contours(cls, i)
        fg = np.load(ce.SAMPLES / cls / f"{i}.npz", allow_pickle=True)["mask"]
        for s in SEEDS:
            near = {(k, n): ce.near_ink(runs[(k, n, s)][i]) for k, n in COLS}
            a_turn, a_r2, _ = ce.a_turn_of(Path(runs[("v2", 16, s)][i]["sketch_image"]).parent,
                                           MAIN / "runs/_semantic_cache", fg)
            for part, c in contours.items():
                total = int(c.sum())
                if total < 30:
                    continue
                row = {"image": i, "class": cls, "part": part, "seed": s, "contour_px": total}
                for k, n in COLS:
                    row[f"{k.upper()}_n{n}"] = round(float((c & near[(k, n)]).sum()) / total, 4)
                row.update({"V2_n16_a_turn": a_turn, "V2_n16_a_r2": a_r2, "reference_same_n32": int(same32)})
                per_seed.append(row)
        print(i, flush=True)
    write_csv(OUT / "rank/per_seed.csv", per_seed)
    groups = {}
    for r in per_seed:
        groups.setdefault((r["image"], r["class"], r["part"]), []).append(r)
    per_part = []
    for (i, cls, part), rs in groups.items():
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("CS_n32", "CS_n16", "V2_n16", "V2_n16_a_turn")}
        row = {"image": i, "class": cls, "part": part, "seeds": len(rs), **{k: round(v, 4) for k, v in m.items()},
               "CS32_minus_CS16": round(m["CS_n32"] - m["CS_n16"], 4),
               "V2n16_minus_CS16": round(m["V2_n16"] - m["CS_n16"], 4),
               "seeds_CS32_gt_CS16": sum(r["CS_n32"] > r["CS_n16"] for r in rs),
               "seeds_V2_gt_CS16": sum(r["V2_n16"] > r["CS_n16"] for r in rs)}
        row["pass"] = int(cls != "airplane" and row["CS32_minus_CS16"] >= T1 and row["V2n16_minus_CS16"] >= T2
                          and m["V2_n16_a_turn"] <= T3)
        per_part.append(row)
    per_part.sort(key=lambda r: (-r["pass"], -r["V2n16_minus_CS16"], r["image"], r["part"]))
    write_csv(OUT / "rank/per_part.csv", per_part)
    short, seen = [], set()
    for r in per_part:
        if r["pass"] and r["image"] not in seen:
            short.append(r)
            seen.add(r["image"])
    write_csv(OUT / "rank/shortlist.csv", short)
    print(f"shortlist {len(short)}: " + " ".join(f"{r['image']}:{r['part']}" for r in short))


# ---------- sheet ----------

def sheet(name, items):
    tiles = OUT / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    runs = {(k, n, s): runs_of(k, n, s) for k, n in COLS for s in SEEDS}
    f4 = {(k, n, s): f4_of(k, n, s) for k, n in COLS for s in SEEDS}
    rec = {(k, n, s): rec_of(k, n, s) for k, n in COLS for s in SEEDS}
    part_rec = {}
    if any(":" in it for it in items):
        for r in mk.rows_of(OUT / "rank/per_seed.csv"):
            part_rec[(r["image"], r["part"], r["seed"])] = r
    rows = []
    for it in items:
        i, _, part = it.partition(":")
        src_in = Path(runs[("v2", 16, 0)][i]["reference_image"])
        ins = {mk.md5(Path(runs[(k, n, s)][i]["reference_image"])) for k, n in COLS for s in SEEDS}
        if len(ins) != 1:
            raise SystemExit(f"{i}: input.png differs between runs")
        dest_in = tiles / f"{i}_in.png"
        if not dest_in.exists():
            Image.open(src_in).convert("RGB").save(dest_in)
        cells = [(dest_in, "入力", mk.rel(src_in))]
        for k, n in COLS:
            for s in SEEDS:
                run = Path(runs[(k, n, s)][i]["sketch_image"]).parent
                dest = tiles / f"{i}_{k}_n{n}_s{s}.png"
                tile(run / "final_svg.svg", dest)
                cap = f"F4 {f4[(k, n, s)][i]:.3f}  Rec {rec[(k, n, s)][i]:.3f}"
                if part:
                    pr = part_rec[(i, part, str(s))][f"{k.upper()}_n{n}"]
                    cap += f"\n{part} {float(pr):.2f}"
                cells.append((dest, cap, mk.rel(run / "final_svg.svg")))
        rows.append((i, runs[("v2", 16, 0)][i]["class_name"], part, cells))
    heads = ["入力"] + [f"{NAMES[k]} {n} 本 s{s}" for k, n in COLS for s in SEEDS]
    write_png(OUT / f"{name}.png", heads, rows)
    write_html(OUT / f"{name}.html", name, heads, rows)
    (OUT / f"{name}_sources.json").write_text(json.dumps(
        [{"image": i, "file": f"tiles/{Path(p).name}", "source": src} for i, _, _, cells in rows for p, _, src in cells],
        indent=1, ensure_ascii=False))
    print(OUT / f"{name}.png")


def write_png(dest, heads, rows, label_w=170, gap=8, head_h=40):
    w = label_w + len(heads) * (CELL + gap) + gap
    h = head_h + len(rows) * (CELL + CAP + gap) + gap
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)
    f, fs = mk.font(17), mk.font(16)
    for j, t in enumerate(heads):
        x = label_w + gap + j * (CELL + gap)
        d.text((x + (CELL - d.textlength(t, font=f)) / 2, 10), t, fill="black", font=f)
    for r, (i, cls, part, cells) in enumerate(rows):
        y = head_h + r * (CELL + CAP + gap)
        d.text((8, y + CELL / 2 - 20), i + (f"\n({part})" if part else ""), fill="black", font=mk.font(20))
        for j, (p, cap, _) in enumerate(cells):
            x = label_w + gap + j * (CELL + gap)
            canvas.paste(Image.open(p).convert("RGB").resize((CELL, CELL), Image.LANCZOS), (x, y))
            d.rectangle([x - 1, y - 1, x + CELL, y + CELL], outline="#BFBFBF", width=1)
            if j:
                d.multiline_text((x + 4, y + CELL + 3), cap, fill="black", font=fs, spacing=2)
        if r:
            d.line([0, y - gap / 2, w, y - gap / 2], fill="#E0E0E0")
    canvas.save(dest)


def write_html(dest, name, heads, rows):
    e = html.escape
    out = ["<!doctype html><meta charset='utf-8'>", f"<title>{e(name)}</title>",
           "<style>body{font-family:sans-serif;background:#fff;color:#000;margin:16px}"
           "table{border-collapse:collapse}td,th{padding:4px;text-align:center;vertical-align:top;font-size:13px}"
           "img{width:200px;height:200px;border:1px solid #bbb;display:block}"
           "th{position:sticky;top:0;background:#fff}.c{white-space:pre-line;font-family:monospace}"
           "td.l{text-align:left;font-weight:bold;vertical-align:middle}</style>",
           "<p>クリックで元の大きさの PNG を開きます。画像の上にカーソルを置くと元の SVG のパスが出ます。</p>",
           "<table><tr><th></th>" + "".join(f"<th>{e(h)}</th>" for h in heads) + "</tr>"]
    for i, cls, part, cells in rows:
        out.append(f"<tr><td class='l'>{e(i)}" + (f"<br>({e(part)})" if part else "") + "</td>")
        for j, (p, cap, src) in enumerate(cells):
            rel = f"tiles/{Path(p).name}"
            out.append(f"<td><a href='{rel}'><img src='{rel}' title='{e(src)}'></a>"
                       f"<div class='c'>{e(cap) if j else ''}</div></td>")
        out.append("</tr>")
    out.append("</table>")
    dest.write_text("\n".join(out), encoding="utf-8")


# ---------- export ----------

def export(specs):
    d = OUT / "export"
    d.mkdir(parents=True, exist_ok=True)
    record = []
    for spec in specs:
        i, k, n, s = spec.split(":")
        row = runs_of(k, int(n), int(s))[i]
        run = Path(row["sketch_image"]).parent
        stem = f"{i}_{k}_n{n}_s{s}"
        targets = [d / f"{stem}.png", d / f"{stem}.svg", d / f"{i}_in.png"]
        if (d / f"{stem}.png").exists():
            print(f"skip {stem} (exists)")
            continue
        mk.svg_png((run / "final_svg.svg").read_text(), targets[0], targets[1], stem)
        if not targets[2].exists():
            mk.input_png(Path(row["reference_image"]), targets[2])
        record.append({"file": f"{stem}.png", "source": mk.rel(run / "final_svg.svg")})
        print(targets[0])
    log = d / "export_log.json"
    old = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(old + record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "rank":
        rank()
    elif cmd == "sheet" and len(sys.argv) > 3:
        sheet(sys.argv[2], sys.argv[3:])
    elif cmd == "export" and len(sys.argv) > 2:
        export(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
