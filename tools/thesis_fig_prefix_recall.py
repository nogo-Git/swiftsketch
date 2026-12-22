#!/usr/bin/env python3
"""卒論の図 1.1・先頭 16 本の図の画像選びに使った値（主表の評価画像 50 枚、乱数 0）。

画像ごとに、outputs/main_v2/summary/per_image.csv の ControlSketch・提案手法（V2）の n = 16・32 の R_out・R_elem と、
提案手法の n = 32 の final_svg.svg の先頭 16 本（と全 32 本）を cairosvg で 512^2 に描いて測った R_out・R_elem を出す。
R_out・R_elem の計算は tools/summarize_main_v2.py の Reference と同じ（σ = 4 px、30 画素未満の要素は除く）。
cairosvg の描画は評価の描画（diffvg の final_sketch.png）と少し違う（全 32 本で per_image.csv との差は R_out で最大 0.013、R_elem で 0.022）。

出力：outputs/thesis_figs/prefix_recall.csv（既にあれば止まる）。CPU だけ。

    OMP_NUM_THREADS=1 python tools/thesis_fig_prefix_recall.py
"""
import csv, sys, re, io, statistics as st
from pathlib import Path
import numpy as np, cairosvg
from PIL import Image
from scipy.ndimage import distance_transform_edt
sys.path.insert(0, "tools")
import summarize_main_v2 as S
from measure_edge_prf import load_ink, INK_THRESHOLD
ROOT=Path(".")
OUT=Path("outputs/thesis_figs/prefix_recall.csv")
assert not OUT.exists(), OUT
import tempfile
TMP=Path(tempfile.mkdtemp())/"sketch.png"
rows=list(csv.DictReader(open("outputs/main_v2/summary/per_image.csv")))
idx={(r["method"],r["n"],r["seed"],r["image"]):r for r in rows}
ref=S.Reference()
def render(svg_text):
    png=cairosvg.svg2png(bytestring=svg_text.encode(), output_width=512, output_height=512, background_color="white")
    return Image.open(io.BytesIO(png))
def recalls(img, cls, image):
    p=str(TMP); img.save(p)
    ink=load_ink(Path(p), INK_THRESHOLD, True)
    outline, contours = ref(cls, image)
    near=distance_transform_edt(~ink)<=4.0
    ro=(outline&near).sum()/outline.sum()
    re_=st.mean((c&near).sum()/c.sum() for c in contours.values()) if contours else float("nan")
    return ro, re_
def prefix_svg(path, k):
    t=Path(path).read_text()
    paths=re.findall(r"<path[^>]*/>", t)
    head=t[:t.find(paths[0])]; tail=t[t.rfind(paths[-1])+len(paths[-1]):]
    return head+"".join(paths[:k])+tail, len(paths)
out=[]
images=sorted(set(r["image"] for r in rows if r["method"]=="V2"))
for im in images:
    cls=re.sub(r"_\d+$","",im)
    v16=idx[("V2","16","0",im)]; c16=idx[("CS","16","0",im)]; v32=idx[("V2","32","0",im)]
    svg32=f"outputs/main_v2/runs/V2_n32_s0/{cls}/{im}/{im}_32_strokes_V2_n32_s0/final_svg.svg"
    full,npth=prefix_svg(svg32,32); pre,_=prefix_svg(svg32,16)
    rf=recalls(render(full),cls,im); rp=recalls(render(pre),cls,im)
    out.append(dict(image=im, npaths=npth, cs16_out=float(c16["R_out"]), cs16_el=float(c16["R_elem"]),
        v16_out=float(v16["R_out"]), v16_el=float(v16["R_elem"]), v32_out=float(v32["R_out"]), v32_el=float(v32["R_elem"]),
        v32cairo_out=rf[0], v32cairo_el=rf[1], pre16_out=rp[0], pre16_el=rp[1],
        cs16_F4=float(c16["F4"]), v16_F4=float(v16["F4"])))
    print(im, {k:(round(v,3) if isinstance(v,float) else v) for k,v in out[-1].items() if k!="image"}, flush=True)
with open(OUT,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
