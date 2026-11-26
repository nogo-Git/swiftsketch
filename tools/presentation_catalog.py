"""発表の質疑用の生成結果のカタログ（1 つの HTML、画像はすべて base64 で埋め込み）。GPU は使わない。

既存の出力（SVG）を描き直してまとめるだけで、最適化・学習・評価は回さない。乱数はすべて seed 0。

描き方
    最適化の出力（ControlSketch・V2）：run の final_svg.svg（512 のキャンバス・太さ 5.0、評価と同じ）を
    cairosvg で白背景 512 px に描き、Lanczos で 256 px に縮小して WebP（lossless ではない、画質 Q）。
    SwiftSketch の出力（224 のキャンバス・太さ 2.0）：最終評価の *_w5 と同じく 512・太さ 5.0 に描き直す
    （make_slides_kenkyukai.swift_to_512）。入力画像：最適化の run の input.png（512）を 256 に縮小。
    クリックで出す拡大表示用に、同じ絵の 512 px 版も埋め込む（FULL = 0 なら埋め込まず、256 px を拡大）。
    数値（F4 = sigma 4 の F-score、Rec = Recognition）は評価済みの CSV から読むだけ。

1. 評価画像 50 枚（outputs/main_v2/summary/per_image.csv の V2・CS、n = 16 / 24 / 32、seed 0）
   ControlSketch は主表の CS（ControlSketch/output_v2_kmeans/KM_n<n>_s0）、提案手法は V2
   （outputs/main_v2/runs/V2_n<n>_s0）。50 枚すべて、クラスごと・番号順。

2. 失敗例・苦手な例（V2、n = 16、seed 0、50 枚から。画像を見る前に決めた規則）
   基準ごとに 2 枚ずつ、A → B → C → D の順に取り、すでに取った画像は飛ばして次点を取る（計 8 枚）。
     A  V2 n16 の F4 が低い順
     B  V2 n16 の Recognition が低い順
     C  DreamSim（距離、小さいほどよい）の V2 − ControlSketch（n16）が大きい順
     D  V2 n16 の絡まり (a')_turn の本数が多い順（同数なら (a) r2 の本数、次に名前。
        tools/slides_candidates_example.a_turn_of、11/5 の turn 版と同じ）
   各行の「何がうまくいっていないか」は、選んだあとに絵を見て書いた（NOTES）。

3. SwiftSketch の生成例（学習に使っていない画像、seed 0）
   学習した 6 クラス：outputs/opt_compare/selection.txt の 120 枚（各 20 枚）から、各クラス random.Random(0)
     で 5 枚（名前順に並べた 20 枚から sample）。提案手法（最適化）は outputs/opt_compare/runs/T<n>_s0。
   学習していない 8 クラス：outputs/swiftsketch_eval/final/lists/unseen40.txt（評価画像の 40 枚）から
     各クラス random.Random(0) で 2 枚。提案手法（最適化）は 1 と同じ outputs/main_v2/runs/V2_n<n>_s0。
   SwiftSketch：最終評価（outputs/swiftsketch_eval/final）の cond_ii（ControlSketch の教師で学習）と
     cond_iii（提案手法の教師で学習）、各クラス 200 枚の教師、10K ステップ、それぞれ学習し直した精製
     ネットワーク（outputs/swiftsketch_runs/cond_*/final.json）、guidance 2.5、gen/<cond>/<set>/s0。
   数値：outputs/swiftsketch_eval/final/summary/per_image.csv（w5、seed 0）。unseen の最適化は 1 と同じ CSV。

出力：outputs/presentation_catalog/catalog.html（既にあれば --overwrite がない限り書かない）

Usage: python tools/presentation_catalog.py select     # 2 の選定を表示（絵は見ない）
       python tools/presentation_catalog.py build [--overwrite]
"""

import base64
import html
import io
import random
import re
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/presentation_catalog"
MAIN = ROOT / "outputs/main_v2"
OPT = ROOT / "outputs/opt_compare"
FINAL = ROOT / "outputs/swiftsketch_eval/final"
NS = (16, 24, 32)
SWIFT_NS = (16, 32)
THUMB, FULL, Q = 256, 512, 80
PER_CRITERION = 2
SWIFT_HELDOUT, SWIFT_UNSEEN = 5, 2

CRITERIA = {
    "A": "V2 16 本の F4 が低い",
    "B": "V2 16 本の Recognition が低い",
    "C": "DreamSim で V2 が ControlSketch より大きく劣る（16 本）",
    "D": "V2 16 本で線の絡まり (a')_turn が多い",
}
# 選んだあとに絵を見て書いた 1 行（select の結果が変われば build は止まる）
NOTES = {
    "flower_0": "細かい花びらが大きな波線にまとめられ、1 枚ずつは描かれない（16 本では外周が途切れる）",
    "house_7": "窓・柱・手すりなどの細部がほとんど描かれず、画像の下と左右の縁に沿った線が入る",
    "guitar_10": "手前に寝かせたギターの胴の内側で線が交差して絡まる（16 本で目立つ）",
    "house_24": "屋根の稜線と窓が波打つ曲線に崩れ、家として読み取りにくい（16 本）",
    "elephant_2": "鼻と牙がはっきり描かれず、顔の中央で縦線が交差する（24・32 本では鼻の位置に大きな楕円）",
    "house_27": "画像の下半分の草地を囲む四角（下と左右の縁に沿った線）に線を使い、屋根の線が交差する",
    "rabbit_1": "耳の付け根で線が交差し頭の輪郭が二重になり、足元に横線が重なる（16 本）",
    "rabbit_0": "重なった 2 羽の境目（顔の付近）で線が交差して絡まり、奥の 1 羽の頭がまとまらない（16 本）",
}


def natural(name):
    cls, _, num = name.rpartition("_")
    return (cls, int(num)) if num.isdigit() else (name, 0)


# ---------- 数値と run ----------

def main_rows():
    """{(method, n, image): row}（main_v2 の per_image、seed 0、CS と V2）"""
    rows = {}
    for r in mk.rows_of(MAIN / "summary/per_image.csv"):
        if r["seed"] == "0" and r["method"] in ("CS", "V2"):
            rows[(r["method"], int(r["n"]), r["image"])] = r
    return rows


def run_dir(row):
    d = Path(row["sketch"]).parent
    if not (d / "final_svg.svg").exists():
        raise SystemExit(f"{d}: final_svg.svg missing")
    return d


def final_rows():
    """{(method, set, n, sample): row}（最終評価の per_image、seed 0、w5）"""
    rows = {}
    for r in mk.rows_of(FINAL / "summary/per_image.csv"):
        if r["seed"] == "0" and r["width"] == "w5":
            rows[(r["method"], r["set"], int(r["n"]), r["sample"])] = r
    return rows


def cap(row):
    return f"F4 {float(row['F4']):.3f} · Rec {float(row['Recognition']):.3f}"


# ---------- 2 の選定 ----------

def tangle_counts(rows, images):
    import slides_candidates_example as ce
    out = {}
    for i in images:
        r = rows[("V2", 16, i)]
        fg = np.load(ce.SAMPLES / r["class"] / f"{i}.npz", allow_pickle=True)["mask"]
        a_turn, a_r2, _ = ce.a_turn_of(run_dir(r), MAIN / "runs/_semantic_cache", fg)
        out[i] = (a_turn, a_r2)
    return out


def select_failures(rows):
    images = sorted({i for (_, _, i) in rows}, key=natural)
    turn = tangle_counts(rows, images)
    v2 = {i: rows[("V2", 16, i)] for i in images}
    cs = {i: rows[("CS", 16, i)] for i in images}
    order = {
        "A": sorted(images, key=lambda i: (float(v2[i]["F4"]), i)),
        "B": sorted(images, key=lambda i: (float(v2[i]["Recognition"]), i)),
        "C": sorted(images, key=lambda i: (-(float(v2[i]["DreamSIM"]) - float(cs[i]["DreamSIM"])), i)),
        "D": sorted(images, key=lambda i: (-turn[i][0], -turn[i][1], i)),
    }
    value = {
        "A": lambda i: f"F4 {float(v2[i]['F4']):.3f}（50 枚中 {order['A'].index(i) + 1} 位の低さ）",
        "B": lambda i: f"Recognition {float(v2[i]['Recognition']):.3f}（50 枚中 {order['B'].index(i) + 1} 位の低さ）",
        "C": lambda i: (f"DreamSim V2 {float(v2[i]['DreamSIM']):.3f} − CS {float(cs[i]['DreamSIM']):.3f} = "
                        f"{float(v2[i]['DreamSIM']) - float(cs[i]['DreamSIM']):+.3f}（50 枚中 {order['C'].index(i) + 1} 位）"),
        "D": lambda i: f"(a')_turn {turn[i][0]} 本、(a) r2 {turn[i][1]} 本（50 枚中 {order['D'].index(i) + 1} 位）",
    }
    chosen = []
    for k in CRITERIA:
        taken = 0
        for i in order[k]:
            if taken == PER_CRITERION:
                break
            if i in (c for c, _, _ in chosen):
                continue
            chosen.append((i, k, value[k](i)))
            taken += 1
    return chosen, order, turn


def select_cmd():
    rows = main_rows()
    chosen, order, turn = select_failures(rows)
    for k in CRITERIA:
        print(k, CRITERIA[k], "上位 5:", " ".join(order[k][:5]))
    print("tangle top:", " ".join(f"{i}:{turn[i][0]}/{turn[i][1]}" for i in order["D"][:6]))
    for i, k, v in chosen:
        print(f"{k} {i}  {v}")


# ---------- 3 の選定 ----------

def swift_images():
    heldout = {}
    for line in (OPT / "selection.txt").read_text().splitlines():
        if line.strip():
            c, f = line.split()
            heldout.setdefault(c, []).append(Path(f).stem)
    unseen = {}
    for line in (FINAL / "lists/unseen40.txt").read_text().splitlines():
        if line.strip():
            c, f = line.split()
            unseen.setdefault(c, []).append(Path(f).stem)
    pick = {}
    for name, groups, k in (("heldout", heldout, SWIFT_HELDOUT), ("unseen40", unseen, SWIFT_UNSEEN)):
        pick[name] = {c: sorted(random.Random(0).sample(sorted(v, key=natural), k), key=natural)
                      for c, v in sorted(groups.items())}
    return pick


# ---------- 描画と埋め込み ----------

def encode(im, size):
    im = im.convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=Q, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def svg_image(text):
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                                  background_color="white")))


class Cell:
    def __init__(self, im, caption, source):
        self.thumb = encode(im, THUMB)
        self.full = encode(im, FULL) if FULL else ""
        self.caption = caption
        self.source = source


def opt_cell(run, caption):
    text = (run / "final_svg.svg").read_text()
    mk.check_512(text, str(run))
    return Cell(svg_image(text), caption, mk.rel(run / "final_svg.svg"))


def swift_cell(svg, caption):
    text = mk.swift_to_512(svg.read_text(), str(svg))
    return Cell(svg_image(text), caption, mk.rel(svg) + "（512・太さ 5.0 に描き直し）")


def input_cell(path):
    im = Image.open(path)
    if im.size != (512, 512):
        raise SystemExit(f"{path}: {im.size}")
    return Cell(im, "", mk.rel(path))


def same_input(paths):
    if len({mk.md5(p) for p in paths}) != 1:
        raise SystemExit(f"input.png differs: {paths}")
    return paths[0]


# ---------- 節 ----------

def section1(rows):
    images = sorted({i for (_, _, i) in rows}, key=natural)
    out = {}
    for i in images:
        rs = {(m, n): rows[(m, n, i)] for m in ("CS", "V2") for n in NS}
        src = same_input([run_dir(r) / "input.png" for r in rs.values()])
        cells = [input_cell(src)] + [opt_cell(run_dir(rs[(m, n)]), cap(rs[(m, n)])) for m in ("CS", "V2") for n in NS]
        out.setdefault(rs[("V2", 16)]["class"], []).append((i, "", cells))
        print("1", i, flush=True)
    return out


def section2(rows):
    chosen, _, _ = select_failures(rows)
    missing = [i for i, _, _ in chosen if i not in NOTES]
    if missing:
        raise SystemExit(f"NOTES missing for {missing}; run select, look at the images and write NOTES")
    out = []
    for i, k, v in chosen:
        rs = {(m, n): rows[(m, n, i)] for m in ("CS", "V2") for n in NS}
        src = same_input([run_dir(r) / "input.png" for r in rs.values()])
        cells = [input_cell(src)] + [opt_cell(run_dir(rs[(m, n)]), cap(rs[(m, n)])) for m in ("CS", "V2") for n in NS]
        out.append((i, f"<b>{html.escape(NOTES[i])}</b><br><span class='why'>選んだ基準 {k}：{html.escape(v)}</span>",
                    cells))
    return out


def section3(rows, frows):
    pick = swift_images()
    out = {}
    for name, groups in pick.items():
        for c, images in groups.items():
            for s in images:
                if name == "heldout":
                    runs = {n: OPT / f"runs/T{n}_s0/{c}/{s}/{s}_{n}_strokes_T{n}_s0" for n in SWIFT_NS}
                    opt_caps = {n: cap(frows[("V2", "opt120", n, s)]) for n in SWIFT_NS}
                else:
                    runs = {n: run_dir(rows[("V2", n, s)]) for n in SWIFT_NS}
                    opt_caps = {n: cap(rows[("V2", n, s)]) for n in SWIFT_NS}
                src = same_input([runs[n] / "input.png" for n in SWIFT_NS])
                cells = [input_cell(src)]
                for n in SWIFT_NS:
                    cells.append(opt_cell(runs[n], opt_caps[n]))
                    for cond in ("cond_ii", "cond_iii"):
                        r = frows[(cond, name, n, s)]
                        svg = FINAL / f"gen/{cond}/{name}/s0/{c}/{s}/n{n}_s0.svg"
                        if Path(r["sketch"]) != svg.with_name(f"n{n}_s0_w5.png"):
                            raise SystemExit(f"{s}: per_image sketch {r['sketch']} vs {svg}")
                        cells.append(swift_cell(svg, cap(r)))
                out.setdefault(name, {}).setdefault(c, []).append((s, "", cells))
                print("3", name, s, flush=True)
    return out, pick


# ---------- HTML ----------

CSS = """
:root{--bg:#fff;--fg:#111;--muted:#666;--line:#ddd;--head:#f6f6f6;--accent:#1f5fbf}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:"Noto Sans CJK JP","Hiragino Sans","Yu Gothic",
 "Meiryo",sans-serif;line-height:1.5}
main{max-width:1960px;margin:0 auto;padding:16px}
h1{font-size:24px;margin:8px 0 4px}h2{font-size:20px;margin:40px 0 4px;padding-top:8px;border-top:2px solid var(--fg)}
h3{font-size:17px;margin:24px 0 6px}
p.cond{margin:4px 0 10px;font-size:14px}p.small,ul.small{font-size:13px;color:var(--muted);margin:4px 0}
a{color:var(--accent)}nav.toc{font-size:14px;border:1px solid var(--line);padding:8px 12px;margin:12px 0}
nav.toc ol{margin:4px 0;padding-left:22px}nav.toc .cls a{margin-right:10px;white-space:nowrap}
table{border-collapse:collapse;width:100%;table-layout:fixed}
th{position:sticky;top:0;background:var(--head);z-index:1;font-size:13px;font-weight:600;padding:4px 2px;
 border-bottom:1px solid var(--line)}
th.grp{font-size:14px}
td{padding:4px 3px;text-align:center;vertical-align:top;border-bottom:1px solid var(--line)}
td.lab{text-align:left;vertical-align:middle;font-size:13px;word-break:break-all}
td.lab .why{color:var(--muted);font-size:12px}
img{width:100%;max-width:256px;aspect-ratio:1;display:block;margin:0 auto;border:1px solid #ccc;cursor:zoom-in;
 background:#fff}
.c{font-size:11.5px;font-family:ui-monospace,Menlo,Consolas,monospace;color:#333;margin-top:2px;white-space:nowrap;
 overflow:hidden;text-overflow:ellipsis}
tr.note td{border-bottom:none;text-align:left;font-size:14px;padding-top:12px}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.82);display:none;align-items:center;justify-content:center;
 flex-direction:column;z-index:10;cursor:zoom-out}
#lb.on{display:flex}#lb img{width:min(88vh,92vw);max-width:none;cursor:zoom-out;border:none}
#lb div{color:#fff;font-size:15px;margin-top:8px;text-align:center;max-width:92vw}
"""

JS = """
(function(){
  var lb=document.getElementById('lb'),big=lb.querySelector('img'),txt=lb.querySelector('div'),cur=null;
  function show(im){cur=im;big.src=im.getAttribute('data-full')||im.src;txt.textContent=im.getAttribute('data-label');
    lb.classList.add('on');}
  function step(d){if(!cur)return;var td=cur.closest('td'),sib=d>0?td.nextElementSibling:td.previousElementSibling;
    while(sib&&!sib.querySelector('img'))sib=d>0?sib.nextElementSibling:sib.previousElementSibling;
    if(sib)show(sib.querySelector('img'));}
  document.addEventListener('click',function(e){var t=e.target;
    if(t.tagName==='IMG'&&t.closest('table')){show(t);}else if(lb.contains(t)){lb.classList.remove('on');cur=null;}});
  document.addEventListener('keydown',function(e){if(!lb.classList.contains('on'))return;
    if(e.key==='Escape'){lb.classList.remove('on');cur=null;}else if(e.key==='ArrowRight')step(1);
    else if(e.key==='ArrowLeft')step(-1);});
})();
"""


def cells_html(label, cells, heads):
    e = html.escape
    out = []
    for j, c in enumerate(cells):
        lab = f"{label} — {heads[j]}" + (f" — {c.caption}" if c.caption else "")
        full = f" data-full='{c.full}'" if c.full else ""
        out.append(f"<td><img loading='lazy' src='{c.thumb}'{full} alt='{e(lab)}' title='{e(c.source)}' "
                   f"data-label='{e(lab)}'><div class='c'>{e(c.caption) or '&nbsp;'}</div></td>")
    return "".join(out)


def table(groups_html, head_rows, ncols, label_w="9%"):
    cols = f"<colgroup><col style='width:{label_w}'>" + "<col>" * ncols + "</colgroup>"
    return f"<table>{cols}<thead>{head_rows}</thead><tbody>{groups_html}</tbody></table>"


def build(overwrite):
    dest = OUT / "catalog.html"
    if dest.exists() and not overwrite:
        raise SystemExit(f"{dest} exists (--overwrite to replace)")
    rows, frows = main_rows(), final_rows()
    s1 = section1(rows)
    s2 = section2(rows)
    s3, pick = section3(rows, frows)
    e = html.escape

    heads1 = ["入力"] + [f"{m} {n} 本" for m in ("ControlSketch", "提案手法") for n in NS]
    head1 = ("<tr><th rowspan=2>画像</th><th rowspan=2>入力</th><th colspan=3 class=grp>ControlSketch</th>"
             "<th colspan=3 class=grp>提案手法（V2）</th></tr><tr>" + "".join(f"<th>{n} 本</th>" for n in NS) * 2
             + "</tr>")
    names3 = ["提案手法（最適化）", "SwiftSketch（ControlSketch で学習）", "SwiftSketch（提案手法で学習）"]
    heads3 = ["入力"] + [f"{t} {n} 本" for n in SWIFT_NS for t in names3]
    head3 = ("<tr><th rowspan=2>画像</th><th rowspan=2>入力</th>"
             + "".join(f"<th colspan=3 class=grp>{n} 本</th>" for n in SWIFT_NS) + "</tr><tr>"
             + "".join(f"<th>{t}</th>" for t in names3) * len(SWIFT_NS) + "</tr>")

    classes1 = list(s1)
    toc = ["<nav class='toc'><b>目次</b><ol>",
           "<li><a href='#s1'>1. 評価画像 50 枚の比較（ControlSketch と提案手法、16 / 24 / 32 本）</a><div class='cls'>"
           + "".join(f"<a href='#s1-{c}'>{c}</a>" for c in classes1) + "</div></li>",
           f"<li><a href='#s2'>2. 失敗例・苦手な例（{len(s2)} 枚）</a></li>",
           "<li><a href='#s3'>3. SwiftSketch の生成例（学習に使っていない画像）</a><div class='cls'>学習した 6 クラス："
           + "".join(f"<a href='#s3-heldout-{c}'>{c}</a>" for c in s3["heldout"]) + "<br>学習していない 8 クラス："
           + "".join(f"<a href='#s3-unseen40-{c}'>{c}</a>" for c in s3["unseen40"]) + "</div></li></ol></nav>"]

    body = ["<h1>生成結果のカタログ</h1>",
            "<p class='small'>すべて乱数 0。スケッチは白背景・線の太さ 5.0（512 px のキャンバス、評価と同じ）で描き、"
            "256 px に縮小して表示。各スケッチの下は F4（sigma 4 の F-score）と Rec（Recognition）。"
            "画像をクリックすると拡大（← → で同じ行の隣、Esc で閉じる）。画像の上にカーソルを置くと元のファイルのパス。</p>",
            *toc]

    body.append("<h2 id='s1'>1. 評価画像 50 枚の比較</h2>"
                "<p class='cond'>条件：ControlSketch = 主表の ControlSketch（ControlSketch/output_v2_kmeans/KM_n&lt;n&gt;_s0）、"
                "提案手法 = 変更後の手法 V2（outputs/main_v2/runs/V2_n&lt;n&gt;_s0）、どちらも最適化、乱数 0。"
                "評価画像 50 枚すべてを選ばずに並べています（クラスごと・番号順）。</p>")
    grp = []
    for c, items in s1.items():
        grp.append(f"<tr class='note' id='s1-{c}'><td colspan=8><b>{e(c)}</b>（{len(items)} 枚）</td></tr>")
        for i, _, cells in items:
            grp.append(f"<tr><td class='lab'>{e(i)}</td>{cells_html(i, cells, heads1)}</tr>")
    body.append(table("".join(grp), head1, 7))

    body.append("<h2 id='s2'>2. 失敗例・苦手な例</h2>"
                "<p class='cond'>条件：1 と同じ出力（ControlSketch 主表・提案手法 V2、乱数 0）。選び方は絵を見る前に決めた："
                "評価画像 50 枚から、次の 4 つの基準で各 2 枚（重なったら次点）。行の上の 1 行は、選んだあとに絵を見て書いたもの。</p>"
                "<ul class='small'>" + "".join(f"<li>{k}：{e(v)}</li>" for k, v in CRITERIA.items()) + "</ul>")
    grp = []
    for i, note, cells in s2:
        grp.append(f"<tr class='note'><td colspan=8>{e(i)}：{note}</td></tr>")
        grp.append(f"<tr><td class='lab'>{e(i)}</td>{cells_html(i, cells, heads1)}</tr>")
    body.append(table("".join(grp), head1, 7))

    body.append("<h2 id='s3'>3. SwiftSketch の生成例（学習に使っていない画像）</h2>"
                "<p class='cond'>条件：SwiftSketch は最終評価の本番と同じ 2 条件（ControlSketch で学習 = cond_ii、"
                "提案手法で学習 = cond_iii。各クラス 200 枚の教師、10K ステップ、それぞれ学習し直した精製ネットワーク、"
                "guidance 2.5、乱数 0）。出力は 224・太さ 2.0 を 512・太さ 5.0 に描き直したもの（評価の w5 と同じ）。"
                "提案手法（最適化）は V2 の最適化（乱数 0）。</p>")
    for name, title, cond in (
            ("heldout", "学習した 6 クラス（学習に使っていない取り分けの画像）",
             f"条件：取り分けのうち V2 の最適化がある 120 枚（outputs/opt_compare/selection.txt、各クラス 20 枚）から、"
             f"各クラス {SWIFT_HELDOUT} 枚を乱数（random.Random(0)）で選んだ。提案手法（最適化）は outputs/opt_compare/runs/T&lt;n&gt;_s0。"),
            ("unseen40", "学習していない 8 クラス",
             f"条件：評価画像のうち学習していない 8 クラスの 40 枚（final/lists/unseen40.txt）から、各クラス {SWIFT_UNSEEN} 枚を"
             f"乱数（random.Random(0)）で選んだ。提案手法（最適化）は 1 と同じ outputs/main_v2/runs/V2_n&lt;n&gt;_s0。")):
        body.append(f"<h3>{title}</h3><p class='cond'>{cond}</p>")
        grp = []
        for c, items in s3[name].items():
            grp.append(f"<tr class='note' id='s3-{name}-{c}'><td colspan=8><b>{e(c)}</b>（{len(items)} 枚）</td></tr>")
            for s, _, cells in items:
                grp.append(f"<tr><td class='lab'>{e(s)}</td>{cells_html(s, cells, heads3)}</tr>")
        body.append(table("".join(grp), head3, 7))

    doc = ("<!doctype html><html lang='ja'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'><title>生成結果のカタログ</title>"
           f"<style>{CSS}</style></head><body><main>{''.join(body)}</main>"
           "<div id='lb'><img alt=''><div></div></div>"
           f"<script>{JS}</script></body></html>")
    if re.search(r"""(src|href)\s*=\s*['"](?!data:|#)""", doc) or "http" in doc.replace("http-equiv", ""):
        raise SystemExit("external reference found")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(dest)
    n_img = doc.count("<img loading")
    print(f"{dest}  {dest.stat().st_size / 1e6:.1f} MB, {n_img} images")
    print("section 3 picks:", pick)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "select":
        select_cmd()
    elif cmd == "build":
        build("--overwrite" in sys.argv[2:])
    else:
        raise SystemExit(__doc__)
