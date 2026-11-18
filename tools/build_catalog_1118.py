"""Self-contained HTML catalog of the sketches of every method on the 120 images of the optimization comparison
(outputs/opt_compare/selection.txt, 20 per class), n 16 / 24 / 32, seed 0. Existing outputs only (no inference).

One row per image, one column per method; class and n are switched at the top, columns chosen with checkboxes,
the column headers stay fixed. Sketches are embedded as SVG (paths only, coordinates rounded to 0.1, drawn as the
evaluation's w5 PNGs: 5.0 px at 512, i.e. stroke-width 2.1875 on the 224 canvas of the model outputs, 5.0 on the
512 canvas of the optimization teachers, shown at the same size), input images as 256 px JPEG in base64. Under every cell F4,
Recognition and R_elem of that image from the evaluation's per_image.csv (heldout or opt120, seed 0, w5);
an empty field when missing, "なし" when the sketch is missing.

Checks done while building (written to <out>/check.txt):
  - each SVG's canvas and stroke width are those the evaluation assumed;
  - the evaluation row's sketch path is the w5 PNG next to the SVG embedded (column -> evaluated output);
  - the embedded SVG, rendered with cairosvg at 512 as the evaluation did, against that w5 PNG (pixel diff);
  - the models of every generation directory (generation.json).

More columns (e.g. the CLIP refinement once evaluated) with --extra KEY=LABEL=EVAL_DIR=METHOD, e.g.
  --extra cliptext="CLIP text"=final_clip=cond_iii_refine_cliptext

Usage: python tools/build_catalog_1118.py [--out DIR] [--extra ...] [--no-render-check]
"""

import argparse
import base64
import csv
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
EV = REPO / "outputs/swiftsketch_eval"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
INPUTS = REPO / "outputs/opt_compare/inputs"
NS = (16, 24, 32)
CLASSES = ("bird", "cat", "dog", "elephant", "fish", "lion")
MAX_BYTES = 50 * 1024 * 1024

# key, label, eval dir, method, kind ("gen": gen/<method>/heldout/s0, "opt": opt/<method>, set opt120)
COLUMNS = [
    ("V2", "教師 V2（最適化）", "final", "V2", "opt"),
    ("CS", "教師 ControlSketch（最適化）", "final", "CS", "opt"),
    ("i", "(i)", "final", "cond_i", "gen"),
    ("ii200", "(ii) 200 枚", "final", "cond_ii", "gen"),
    ("ii500", "(ii) 500 枚", "final_3000", "cond_ii", "gen"),
    ("iii200", "(iii) 200 枚", "final", "cond_iii", "gen"),
    ("iii500", "(iii) 500 枚", "final_3000", "cond_iii", "gen"),
    ("a1", "(iii) 500 枚＋重み付け α=1", "final_wpoints", "cond_iii_a1_d4_stroke0.5_norm", "gen"),
    ("a3", "(iii) 500 枚＋重み付け α=3", "final_wpoints", "cond_iii_a3_d4_stroke0.5_norm", "gen"),
    ("order", "(iii) 500 枚＋線の並べ替え", "final_order", "cond_iii_order", "gen"),
    ("ref", "参考（ControlSketch 教師 約 800 枚/クラス）", "final", "cond_ref", "gen"),
    ("public", "公開モデル", "final", "public", "gen"),
]
# width, stroke in the file, stroke drawn: 5.0 px at 512 as the evaluation (W5 = 5.0 * 224 / 512 on the 224 canvas)
CANVAS = {"gen": ("224", "2.0", "2.1875"), "opt": ("512", "5.0", "5.0")}
METRICS = ("F4", "Recognition", "R_elem")


def selection():
    rows = [line.split() for line in SELECTION.read_text().splitlines() if line.strip()]
    return [(c, Path(f).stem) for c, f in rows]


def svg_dir(col, c, s):
    _, _, ev, method, kind = col
    if kind == "opt":
        return EV / ev / "opt" / method / c / s
    return EV / ev / "gen" / method / "heldout/s0" / c / s


def compact_svg(path, kind):
    """The paths of the SVG (all black, opacity 1, no fill), coordinates to 0.1, in one <g> drawn as the w5 PNG."""
    text = path.read_text()
    width, stroke, drawn = CANVAS[kind]
    if f'width="{width}"' not in text or f'height="{width}"' not in text:
        raise SystemExit(f"{path}: not a {width} canvas")
    paths = re.findall(r"<path ([^>]*)/>", text)
    if not paths or len(paths) != text.count("<path"):
        raise SystemExit(f"{path}: unexpected paths")
    ds = []
    for attrs in paths:
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        if (a.get("stroke-width"), a.get("fill"), a.get("stroke"), a.get("stroke-opacity", "1.0")) != (
                stroke, "none", "rgb(0, 0, 0)", "1.0"):
            raise SystemExit(f"{path}: unexpected stroke attributes {a}")
        ds.append(re.sub(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", lambda m: f"{float(m.group()):.1f}".rstrip("0").rstrip("."),
                         a["d"]))
    body = "".join(f'<path d="{d}"/>' for d in ds)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {width}"><rect width="{width}" '
            f'height="{width}" fill="#fff"/><g fill="none" stroke="#000" stroke-width="{drawn}" '
            f'stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>')


def read_metrics(columns):
    """{(key, class, sample, n): (row, {metric: value})} from the evaluations' per_image.csv"""
    wanted = {}
    for col in columns:
        wanted.setdefault(col[2], {})[col[3]] = col
    out = {}
    for ev, methods in wanted.items():
        with (EV / ev / "summary/per_image.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                col = methods.get(r["method"])
                if col is None or r["seed"] != "0" or r["width"] != "w5":
                    continue
                if r["set"] != ("opt120" if col[4] == "opt" else "heldout"):
                    continue
                key = (col[0], r["class"], r["sample"], int(r["n"]))
                if key in out:
                    raise SystemExit(f"{ev} {r['method']}: two rows for {key}")
                out[key] = (r, {m: r[m] for m in METRICS})
    return out


def input_jpeg(c, s):
    with np.load(INPUTS / c / f"{s}.npz", allow_pickle=True) as z:
        im = Image.open(io.BytesIO(z["image"].item())).convert("RGB")
    im = im.resize((256, 256), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_diff(svg_text, png):
    import cairosvg

    a = np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg_text.encode(), output_width=512,
                                                          output_height=512, background_color="white")))
                   .convert("L"), dtype=np.int16)
    b = np.asarray(Image.open(png).convert("L"), dtype=np.int16)
    d = np.abs(a - b)
    return float(d.mean()), float((d > 64).mean())


def fmt(v):
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return ""


def build(columns, rows, render_check, log):
    metrics = read_metrics(columns)
    data, missing, diffs = [], [], {}
    for c, s in rows:
        item = {"c": c, "s": s, "in": input_jpeg(c, s), "x": {}}
        for n in NS:
            cells = {}
            for col in columns:
                key, kind = col[0], col[4]
                d = svg_dir(col, c, s)
                svg, png = d / f"n{n}_s0.svg", d / f"n{n}_s0_w5.png"
                m = metrics.get((key, c, s, n))
                if not svg.exists():
                    missing.append(f"{key} {c}/{s} n{n}")
                    cells[key] = None
                    continue
                text = compact_svg(svg, kind)
                if m is not None and Path(m[0]["sketch"]) != png:
                    raise SystemExit(f"{key} {c}/{s} n{n}: evaluated {m[0]['sketch']}, embedding {svg}")
                if render_check and png.exists():
                    diffs.setdefault(key, []).append((render_diff(text, png), f"{c}/{s} n{n}"))
                cells[key] = {"v": text, "m": [fmt(m[1][k]) if m else "" for k in METRICS]}
            item["x"][str(n)] = cells
        data.append(item)
    log.append(f"missing sketches: {len(missing)}" + ("" if not missing else " — " + ", ".join(missing[:20])))
    nmet = {col[0]: sum((col[0], c, s, n) in metrics for c, s in rows for n in NS) for col in columns}
    log.append("evaluation rows found per column (of 360): " + ", ".join(f"{k} {v}" for k, v in nmet.items()))
    if render_check:
        log.append("render check (embedded SVG via cairosvg at 512 vs the evaluation's w5 PNG; mean |diff| /255, "
                   "share of pixels differing by > 64):")
        for key, vals in diffs.items():
            worst = max(vals, key=lambda v: v[0][0])
            log.append(f"  {key:7s} {len(vals)} images, mean {np.mean([v[0][0] for v in vals]):.3f}, "
                       f"worst {worst[0][0]:.3f} / {worst[0][1]:.4f} ({worst[1]})")
    return data


PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SwiftSketch catalog</title>
<style>
:root{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd;--head:#f4f4f4;--acc:#1f5fbf}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,"Hiragino Sans","Noto Sans CJK JP",sans-serif}
#bar{position:sticky;top:0;z-index:3;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}
#bar .grp{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
#bar .lbl{color:var(--mut);margin-right:4px}
#bar button{border:1px solid var(--line);background:var(--bg);color:var(--fg);padding:3px 10px;border-radius:4px;cursor:pointer;font:inherit}
#bar button.on{background:var(--acc);border-color:var(--acc);color:#fff}
#bar label{white-space:nowrap;font-size:12px}
#wrap{overflow:auto;height:calc(100vh - var(--barh,90px))}
table{border-collapse:separate;border-spacing:0}
th,td{border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:4px;vertical-align:top;text-align:center}
thead th{position:sticky;top:0;z-index:2;background:var(--head);font-weight:600;font-size:12px;width:var(--cell);max-width:var(--cell)}
th.id,td.id{position:sticky;left:0;z-index:1;background:var(--head);font-size:12px;text-align:left;white-space:nowrap}
thead th.id{z-index:3}
.cell{width:var(--cell);height:var(--cell);display:block}
.cell svg,.cell img{width:100%;height:100%;display:block}
.none{width:var(--cell);height:var(--cell);display:flex;align-items:center;justify-content:center;color:var(--mut);background:#fafafa}
.m{font-size:10.5px;color:var(--mut);margin-top:2px;line-height:1.3;font-variant-numeric:tabular-nums}
.note{font-size:12px;color:var(--mut)}
</style></head><body>
<div id="bar">
 <div class="grp"><span class="lbl">クラス</span><span id="cls"></span></div>
 <div class="grp"><span class="lbl">n</span><span id="ns"></span></div>
 <div class="grp"><span class="lbl">大きさ</span><span id="sz"></span></div>
 <div class="grp" id="cols"><span class="lbl">列</span></div>
 <div class="note">seed 0・太さ 5.0（評価と同じ）．セルの下：F4 / Recognition / 構成要素の再現率（空欄＝評価値なし）</div>
</div>
<div id="wrap"><table id="t"></table></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const st={c:D.classes[0],n:'32',cols:new Set(['in',...D.cols.map(c=>c.k)]),cell:180};
const esc=s=>s.replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
function btns(id,vals,cur,set,lab){const el=document.getElementById(id);el.innerHTML='';
 vals.forEach(v=>{const b=document.createElement('button');b.textContent=lab?lab(v):v;if(String(v)===String(cur()))b.className='on';
  b.onclick=()=>{set(v);draw();};el.appendChild(b);});}
function bar(){btns('cls',D.classes,()=>st.c,v=>st.c=v);btns('ns',D.ns,()=>st.n,v=>st.n=String(v));
 btns('sz',[120,180,260],()=>st.cell,v=>st.cell=v,v=>v+' px');
 const g=document.getElementById('cols');g.querySelectorAll('label').forEach(l=>l.remove());
 [{k:'in',l:'入力画像'},...D.cols].forEach(c=>{const l=document.createElement('label');const i=document.createElement('input');
  i.type='checkbox';i.checked=st.cols.has(c.k);i.onchange=()=>{i.checked?st.cols.add(c.k):st.cols.delete(c.k);draw();};
  l.appendChild(i);l.append(' '+c.l);g.appendChild(l);});}
function draw(){bar();document.documentElement.style.setProperty('--cell',st.cell+'px');
 const cols=D.cols.filter(c=>st.cols.has(c.k));const showIn=st.cols.has('in');
 let h='<thead><tr><th class="id">画像 ID</th>'+(showIn?'<th>入力画像</th>':'')+cols.map(c=>'<th>'+esc(c.l)+'</th>').join('')+'</tr></thead><tbody>';
 D.rows.filter(r=>r.c===st.c).forEach(r=>{h+='<tr><td class="id">'+esc(r.s)+'</td>';
  if(showIn)h+='<td><img class="cell" src="'+r.in+'" alt="'+esc(r.s)+'"></td>';
  const x=r.x[st.n];cols.forEach(c=>{const v=x[c.k];
   if(!v){h+='<td><div class="none">なし</div><div class="m">&nbsp;</div></td>';return;}
   h+='<td><div class="cell">'+v.v+'</div><div class="m">F4 '+(v.m[0]||'–')+' / Rec '+(v.m[1]||'–')+'<br>R_elem '+(v.m[2]||'–')+'</div></td>';});
  h+='</tr>';});
 document.getElementById('t').innerHTML=h+'</tbody>';
 document.documentElement.style.setProperty('--barh',document.getElementById('bar').offsetHeight+'px');}
window.addEventListener('resize',()=>document.documentElement.style.setProperty('--barh',document.getElementById('bar').offsetHeight+'px'));
draw();
</script></body></html>
"""


def page(columns, rows, data):
    payload = {"classes": sorted({c for c, _ in rows}, key=CLASSES.index), "ns": list(NS),
               "cols": [{"k": col[0], "l": col[1]} for col in columns], "rows": data}
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return PAGE.replace("__DATA__", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "outputs/catalog_1118"))
    ap.add_argument("--extra", action="append", default=[], help="KEY=LABEL=EVAL_DIR=METHOD (heldout, seed 0)")
    ap.add_argument("--no-render-check", action="store_true")
    ap.add_argument("--name", default="swiftsketch_catalog", help="file stem of the HTML (and of <name>_check.txt "
                    "when not the default)")
    opts = ap.parse_args()
    columns = list(COLUMNS)
    for e in opts.extra:
        key, rest = e.split("=", 1)
        label, ev, method = rest.rsplit("=", 2)  # the label may contain "="
        columns.append((key, label, ev, method, "gen"))
    if len({c[0] for c in columns}) != len(columns):
        raise SystemExit("duplicate column keys")
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = selection()
    log = [f"images {len(rows)}, n {NS}, seed 0, columns {len(columns)}"]
    for col in columns:
        if col[4] == "gen":
            g = json.loads((EV / col[2] / "gen" / col[3] / "heldout/s0/generation.json").read_text())
            log.append(f"  {col[0]:7s} {col[2]}/gen/{col[3]}: model {g.get('model')}, refine {g.get('refine')}, "
                       f"cut_from {g.get('cut_from')}")
        else:
            log.append(f"  {col[0]:7s} {col[2]}/opt/{col[3]} (optimization, 512 canvas)")
    data = build(columns, rows, not opts.no_render_check, log)
    whole = page(columns, rows, data)
    target = out / f"{opts.name}.html"
    if len(whole.encode()) <= MAX_BYTES:
        target.write_text(whole)
        log.append(f"{target}: {target.stat().st_size / 1e6:.2f} MB")
    else:
        for c in CLASSES:
            sub = [(cc, s) for cc, s in rows if cc == c]
            p = out / f"{opts.name}_{c}.html"
            p.write_text(page(columns, sub, [d for d in data if d["c"] == c]))
            log.append(f"{p}: {p.stat().st_size / 1e6:.2f} MB")
    check = "check.txt" if opts.name == "swiftsketch_catalog" else f"{opts.name}_check.txt"
    (out / check).write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
