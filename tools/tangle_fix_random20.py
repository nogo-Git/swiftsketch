"""Task 8: blind judgement of every stroke of the V2 and ControlSketch teachers on 20 random
images (n = 16), to measure how often real tangles occur and whether they are specific to V2.

  python tools/tangle_fix_random20.py build
      Images: 5 per class of cat, dog, elephant, lion from outputs/teacher_v2/selection_v2.txt,
      excluding the 30 images of outputs/tangle_fix/selection.txt; numpy seed 20261108
      (selection.txt in the output dir). Strokes: V2 = svg_16s of the V2 teacher run
      (svg_logs/svg_iter2000.svg, optimization frame; = final_svg up to the frame transform),
      ControlSketch = svg_16s of the original teacher npz moved into the optimization frame
      with the image's transform (as task 1). Both drawn the same way (512 canvas, same
      width and colour). 640 strokes shuffled (seed 20261108), d001..d640; 10 per page
      (pageNN.png) and the halves (pageNN_a.png, pageNN_b.png, 5 each).
      Writes analysis/blind_random20/for_judge/ (PNGs, judge_d640.csv, README_judge.md),
      KEY_d640.csv outside it, and zips/for_judge_dNNN-dMMM.zip (10 pages each: the PNGs,
      the halves, the README and the matching rows of judge_d640.csv; never the key).
  python tools/tangle_fix_random20.py summarize FILLED_CSV
      T/L/A per method, real tangles per image (T; T + A), V2 - ControlSketch (paired
      bootstrap 95% interval over images, Wilcoxon), T among r2-flagged / not flagged
      strokes, by class, and the strokes whose note says 別の脚. -> summary.md
  python tools/tangle_fix_random20.py make_human_check FILLED_CSV
      Every stroke Claude judged T and as many judged L (seed 20261108), shuffled, e01...;
      4 panels per stroke (whole, zoom x2, zoom + part contours, zoom + start/end), 4 per
      page -> human_check/for_judge/ (PNGs, judge_human.csv, README_human.md),
      human_check/KEY_human.csv.
  python tools/tangle_fix_random20.py summarize_human FILLED_CSV HUMAN_CSV
      Real tangles per image counted with the strokes the human judged T (the strokes
      Claude judged L or A stay as Claude judged them), and the agreement with Claude.
"""

from __future__ import annotations

import csv
import statistics as st
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tangle_common  # noqa: E402
from tangle_common import CS_TRAIN, TEACHER, cache_dir_for, draw_contours, load_instances, parse_svg, point_dists, run_dir, sample_bezier, straddle  # noqa: E402
from tangle_figures import opt_frame_image  # noqa: E402
from tangle_fix_blind_all import font, zoom  # noqa: E402
from tangle_fix_human32 import contour_image, crop_zoom, to_zoom, zoom_box  # noqa: E402
from tangle_measure import apply_inverse, fit_transform  # noqa: E402

tangle_common.EXCLUSIVE = True
OUT = ROOT / "outputs/tangle_fix/analysis/blind_random20"
FJ = OUT / "for_judge"
CLASSES = ["cat", "dog", "elephant", "lion"]
PER_CLASS = 5
SEED = 20261108
TURN_TH = 3.0
METHODS = ["v2", "cs"]
T = 280
ROWS = 10
PAGES_PER_ZIP = 10
B = 10000

README = """# 判定の手引き

各行は 1 本の線（赤）です。列は左から次の 4 つです。
1. 入力画像
2. 部位の輪郭
3. スケッチ全体（その線を赤、ほかの線を黒）
4. 拡大図（線の外接矩形を 1.5 倍に広げた範囲）

`judge_d640.csv` の judgement に、次のどれかを記入してください（note は自由）。
- **T**：画像にない線です。隣の部位への橋渡しや、画像にないループがこれにあたります。
  - 片側が脚の中を通る線や、途中で閉じる線も T です。
- **L**：画像の線（輪郭・縁・地面など）に沿う線です。
  - 脚の左右の縁に沿う U 字は、脚の輪郭なので L です。
  - 輪郭に沿っているが別の脚に移っている線も L とし、note に「別の脚」と書いてください。
- **A**：どちらとも決められない線です。
"""

README_HUMAN = """# 判定の手引き（人の確認）

各行の 4 つの図は、同じ 1 本の線（赤）を示しています。
1. 入力画像の全体と赤い線
2. 拡大図（線の外接矩形を 2 倍に広げた範囲）
3. 2 と同じ範囲に、部位の輪郭（SAM 3 のインスタンスごとに色分け）を重ねたもの
4. 2 と同じ範囲に、始点（●）と終点（▲）を付けたもの

`judge_human.csv` の judgement に、次のどれかを記入してください（note は自由）。
- **T**：画像にない線です。隣の部位への橋渡しや、画像にないループがこれにあたります。
  - 片側が脚の中を通る線や、途中で閉じる線も T です。
- **L**：画像の線に沿う線です。
  - 脚の左右の縁に沿う U 字は、脚の輪郭なので L です。
  - 輪郭に沿っているが別の脚に移っている線も L とし、note に「別の脚」と書いてください。
- **A**：どちらとも決められない線です。
"""


def select_images():
    excluded = {l.split()[1] for l in open(ROOT / "outputs/tangle_fix/selection.txt") if l.strip() and not l.startswith("#")}
    pool = [l.split()[:2] for l in open(TEACHER / "selection_v2.txt") if l.strip()]
    rng = np.random.default_rng(SEED)
    out = []
    for cls in CLASSES:
        cand = sorted(s.replace(".npz", "") for c, s in pool if c == cls and s.replace(".npz", "") not in excluded)
        out += [(cls, cand[i]) for i in sorted(rng.choice(len(cand), size=PER_CLASS, replace=False))]
    return out, rng


def strokes(cls, s):
    """Both methods' n=16 strokes in the optimization frame, the frame transform, instances."""
    npz = np.load(TEACHER / f"data/{cls}/{s}.npz")
    insts = load_instances(cache_dir_for(cls, s), npz["mask"])
    rd = run_dir(cls, s, 16)
    v2 = parse_svg(open(rd / "svg_logs/svg_iter2000.svg").read())
    A, resid, _ = fit_transform(v2, parse_svg(str(npz["svg_16s"])))
    key = parse_svg(str(np.load(CS_TRAIN / f"{cls}/{s}.npz")["svg_16s"]))
    cs = apply_inverse(A, key).reshape(key.shape)
    img = opt_frame_image(Image.open(rd / "input.png").convert("RGB"), A)
    return {"v2": v2, "cs": cs}, A, resid, insts, img


def flags(cp, insts):
    pts = sample_bezier(cp)
    f, _ = straddle(insts, point_dists(insts, pts), 6)
    seg = np.diff(pts, axis=1)
    ang = np.arctan2(seg[..., 1], seg[..., 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(ang, axis=1)))).sum(axis=1)
    return f, turn


def row_image(rid, cls, cp, k, insts, img):
    pts_all = sample_bezier(cp, 64)
    pts = pts_all[k]
    cont = Image.blend(draw_contours(insts), Image.new("RGB", (512, 512), "white"), 0.2)
    sk = Image.blend(img, Image.new("RGB", img.size, "white"), 0.65)
    d = ImageDraw.Draw(sk)
    for kk in range(len(cp)):
        if kk != k:
            d.line([tuple(p) for p in pts_all[kk]], fill=(0, 0, 0), width=2)
    d.line([tuple(p) for p in pts], fill=(220, 20, 20), width=5)
    row = Image.new("RGB", (4 * T, T + 24), "white")
    for q, im in enumerate((img.resize((T, T)), cont.resize((T, T)), sk.resize((T, T)), zoom(img, pts))):
        row.paste(im, (q * T, 24))
    ImageDraw.Draw(row).text((4, 4), f"{rid}  {cls}", fill=(0, 0, 0), font=font())
    return row


def save_page(rows, path, title):
    page = Image.new("RGB", (4 * T, (T + 24) * len(rows) + 30), "white")
    for r, im in enumerate(rows):
        page.paste(im, (0, 30 + r * (T + 24)))
    ImageDraw.Draw(page).text((4, 6), title, fill=(0, 0, 0), font=font())
    page.save(path)


def build():
    imgs, rng = select_images()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "selection.txt", "w") as f:
        f.write(f"# task 8: {PER_CLASS} images per class of {', '.join(CLASSES)} from outputs/teacher_v2/selection_v2.txt,\n"
                f"# excluding the 30 images of outputs/tangle_fix/selection.txt; numpy default_rng({SEED}),\n"
                "# per class rng.choice over the sorted candidates (classes in this order), sorted picks.\n")
        for cls, s in imgs:
            f.write(f"{cls} {s}\n")
    items, cache = [], {}
    for cls, s in imgs:
        cps, A, resid, insts, img = strokes(cls, s)
        assert resid < 0.01, (s, resid)
        cache[s] = (cls, cps, insts, img)
        for m in METHODS:
            f, turn = flags(cps[m], insts)
            for k in range(len(cps[m])):
                items.append(dict(method=m, cls=cls, sample=s, stroke=k, r2=bool(f[k]), turn=round(float(turn[k]), 3)))
    order = rng.permutation(len(items))
    FJ.mkdir(parents=True, exist_ok=True)
    key, judge, rows = [], [], []
    for j, i in enumerate(order, 1):
        it = items[i]
        did = f"d{j:03d}"
        key.append(dict(id=did, **it))
        judge.append(dict(id=did, cls=it["cls"], judgement="", note=""))
        cls, cps, insts, img = cache[it["sample"]]
        rows.append(row_image(did, cls, cps[it["method"]], it["stroke"], insts, img))
    n_pages = (len(rows) + ROWS - 1) // ROWS
    head = "columns: input | part contours | sketch (stroke in red) | zoom (bbox x1.5)"
    for p in range(n_pages):
        rr = rows[p * ROWS:(p + 1) * ROWS]
        save_page(rr, FJ / f"page{p + 1:02d}.png", f"page {p + 1} / {n_pages}   {head}")
        save_page(rr[:5], FJ / f"page{p + 1:02d}_a.png", f"page {p + 1}a / {n_pages}   {head}")
        if rr[5:]:
            save_page(rr[5:], FJ / f"page{p + 1:02d}_b.png", f"page {p + 1}b / {n_pages}   {head}")
    with open(FJ / "judge_d640.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "cls", "judgement", "note"])
        w.writeheader()
        w.writerows(judge)
    (FJ / "README_judge.md").write_text(README, encoding="utf-8")
    with open(OUT / "KEY_d640.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(key[0]))
        w.writeheader()
        w.writerows(key)
    zdir = OUT / "zips"
    zdir.mkdir(exist_ok=True)
    for z0 in range(0, n_pages, PAGES_PER_ZIP):
        pages = range(z0 + 1, min(z0 + PAGES_PER_ZIP, n_pages) + 1)
        lo, hi = (pages[0] - 1) * ROWS + 1, min(pages[-1] * ROWS, len(judge))
        name = f"for_judge_d{lo:03d}-d{hi:03d}.zip"
        with zipfile.ZipFile(zdir / name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in pages:
                for suf in ("", "_a", "_b"):
                    fp = FJ / f"page{p:02d}{suf}.png"
                    if fp.exists():
                        z.write(fp, f"for_judge/{fp.name}")
            z.write(FJ / "README_judge.md", "for_judge/README_judge.md")
            part = ["id,cls,judgement,note"] + [f"{r['id']},{r['cls']},," for r in judge[lo - 1:hi]]
            z.writestr("for_judge/judge_d640.csv", "\n".join(part) + "\n")
        print(name, f"pages {pages[0]}-{pages[-1]}")
    print(f"{len(imgs)} images, {len(items)} strokes ({sum(i['r2'] for i in items)} r2-flagged), {n_pages} pages")


# ------------------------------------------------------------------ summaries
def load_filled(path):
    return {r["id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def boot_ci(d, rng):
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def tables(K, lab, title):
    """lab: id -> T/L/A. Returns markdown lines."""
    rng = np.random.default_rng(SEED)
    imgs = sorted({(k["cls"], k["sample"]) for k in K})
    cnt = {(m, s): Counter() for m in METHODS for _, s in imgs}
    for k in K:
        cnt[(k["method"], k["sample"])][lab.get(k["id"], "")] += 1
    md = [f"## {title}\n", "| 手法 | T | L | A | 未判定 | T 本/画像 | T+A 本/画像 |", "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        c = sum((cnt[(m, s)] for _, s in imgs), Counter())
        und = sum(v for kk, v in c.items() if kk not in ("T", "L", "A"))
        md.append(f"| {m} | {c['T']} | {c['L']} | {c['A']} | {und} | {c['T'] / len(imgs):.2f} | {(c['T'] + c['A']) / len(imgs):.2f} |")

    def diff(sub, name):
        d = [cnt[("v2", s)]["T"] - cnt[("cs", s)]["T"] for _, s in sub]
        da = [cnt[("v2", s)]["T"] + cnt[("v2", s)]["A"] - cnt[("cs", s)]["T"] - cnt[("cs", s)]["A"] for _, s in sub]
        p = wilcoxon(d).pvalue if len(d) > 1 and any(x != 0 for x in d) else 1.0
        pa = wilcoxon(da).pvalue if len(da) > 1 and any(x != 0 for x in da) else 1.0
        lo, hi = boot_ci(d, rng)
        loa, hia = boot_ci(da, rng)
        v2 = st.mean(cnt[("v2", s)]["T"] for _, s in sub)
        cs = st.mean(cnt[("cs", s)]["T"] for _, s in sub)
        return (f"| {name} | {len(sub)} | {v2:.2f} | {cs:.2f} | {st.mean(d):+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.3g} | "
                f"{st.mean(da):+.2f} | [{loa:+.2f}, {hia:+.2f}] | {pa:.3g} |")
    md += ["\n### V2 − ControlSketch（T 本/画像、画像で対応、ブートストラップ 95% 区間、Wilcoxon）\n",
           "| 範囲 | 画像 | V2 T/画像 | CS T/画像 | 差 T | 95% 区間 | p | 差 T+A | 95% 区間 | p |",
           "|---|---|---|---|---|---|---|---|---|---|", diff(imgs, "全体")]
    for cls in CLASSES:
        md.append(diff([x for x in imgs if x[0] == cls], cls))
    md += ["\n### r2 で拾った線・拾わなかった線の T\n", "| 手法 | r2 で拾った：T / 本数 | 拾わなかった：T / 本数 | T のうち r2 で拾った割合 |", "|---|---|---|---|"]
    for m in METHODS:
        a = [k for k in K if k["method"] == m and k["r2"] == "True"]
        b = [k for k in K if k["method"] == m and k["r2"] != "True"]
        ta, tb = sum(lab.get(k["id"]) == "T" for k in a), sum(lab.get(k["id"]) == "T" for k in b)
        md.append(f"| {m} | {ta} / {len(a)}（適合率 {100 * ta / max(len(a), 1):.0f}%） | {tb} / {len(b)} | "
                  f"{100 * ta / max(ta + tb, 1):.0f}%（見逃し {100 * tb / max(ta + tb, 1):.0f}%） |")
    return md


def summarize(filled):
    J = load_filled(filled)
    K = list(csv.DictReader(open(OUT / "KEY_d640.csv", encoding="utf-8")))
    lab = {i: r["judgement"].strip().upper() for i, r in J.items()}
    md = [f"判定：{filled}（未判定 {sum(lab.get(k['id'], '') not in ('T', 'L', 'A') for k in K)} 本）\n"]
    md += tables(K, lab, "Claude の判定")
    md += ["\n### クラス別（T・L・A の本数）\n", "| クラス | 手法 | T | L | A |", "|---|---|---|---|---|"]
    for cls in CLASSES:
        for m in METHODS:
            c = Counter(lab.get(k["id"]) for k in K if k["cls"] == cls and k["method"] == m)
            md.append(f"| {cls} | {m} | {c['T']} | {c['L']} | {c['A']} |")
    md += ["\n### note に「別の脚」とある線\n"]
    for m in METHODS:
        n = sum("別の脚" in J.get(k["id"], {}).get("note", "") for k in K if k["method"] == m)
        md.append(f"- {m}：{n} 本")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def human_panels(cls, s, method, k):
    cps, A, _, insts, img = strokes(cls, s)
    pts = sample_bezier(cps[method], 128)[k]
    box = zoom_box(pts)
    zp = to_zoom(pts, box)
    p1 = img.copy()
    ImageDraw.Draw(p1).line([tuple(p) for p in pts], fill=(230, 0, 0), width=4)
    p1 = p1.resize((360, 360), Image.BILINEAR)
    p2 = crop_zoom(img, box)
    ImageDraw.Draw(p2).line(zp, fill=(230, 0, 0), width=4)
    base = Image.blend(img, Image.new("RGB", img.size, "white"), 0.55).convert("RGBA")
    base.alpha_composite(contour_image(insts, img.width))
    p3 = crop_zoom(base.convert("RGB"), box)
    ImageDraw.Draw(p3).line(zp, fill=(230, 0, 0), width=4)
    p4 = crop_zoom(img, box)
    d = ImageDraw.Draw(p4)
    d.line(zp, fill=(230, 0, 0), width=4)
    (sx, sy), (ex, ey) = zp[0], zp[-1]
    r = 9
    d.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    d.polygon([(ex, ey - r - 2), (ex - r - 1, ey + r), (ex + r + 1, ey + r)], fill=(0, 200, 255), outline=(0, 0, 0))
    return [p1, p2, p3, p4]


def make_human_check(filled):
    J = load_filled(filled)
    K = list(csv.DictReader(open(OUT / "KEY_d640.csv", encoding="utf-8")))
    lab = {i: r["judgement"].strip().upper() for i, r in J.items()}
    t = [k for k in K if lab.get(k["id"]) == "T"]
    l = [k for k in K if lab.get(k["id"]) == "L"]
    rng = np.random.default_rng(SEED)
    l_pick = [l[i] for i in sorted(rng.choice(len(l), size=min(len(t), len(l)), replace=False))]
    items = [("T", k) for k in t] + [("L", k) for k in l_pick]
    order = rng.permutation(len(items))
    H = OUT / "human_check"
    HF = H / "for_judge"
    HF.mkdir(parents=True, exist_ok=True)
    key, judge, rows = [], [], []
    TT = 360
    for j, i in enumerate(order, 1):
        g, k = items[i]
        eid = f"e{j:03d}"
        key.append(dict(id=eid, claude=g, d_id=k["id"], method=k["method"], cls=k["cls"], sample=k["sample"],
                        stroke=k["stroke"], r2=k["r2"], claude_note=J[k["id"]]["note"]))
        judge.append(dict(id=eid, cls=k["cls"], judgement="", note=""))
        ps = human_panels(k["cls"], k["sample"], k["method"], int(k["stroke"]))
        row = Image.new("RGB", (4 * TT + 30, TT + 30), "white")
        for q, p in enumerate(ps):
            row.paste(p, (q * (TT + 10), 30))
        ImageDraw.Draw(row).text((4, 6), f"{eid}  {k['cls']}", fill=(0, 0, 0), font=font(16))
        rows.append(row)
    per = 4
    n_pages = (len(rows) + per - 1) // per
    for p in range(n_pages):
        page = Image.new("RGB", (4 * TT + 30, 40 + (TT + 30) * per), "white")
        for r, im in enumerate(rows[p * per:(p + 1) * per]):
            page.paste(im, (0, 40 + r * (TT + 30)))
        ImageDraw.Draw(page).text((4, 8), f"page {p + 1} / {n_pages}   1 whole | 2 zoom (bbox x2) | 3 zoom + part contours | "
                                          "4 zoom + start (circle) / end (triangle)", fill=(0, 0, 0), font=font(16))
        page.save(HF / f"page{p + 1:02d}.png")
    with open(HF / "judge_human.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "cls", "judgement", "note"])
        w.writeheader()
        w.writerows(judge)
    (HF / "README_human.md").write_text(README_HUMAN, encoding="utf-8")
    with open(H / "KEY_human.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(key[0]))
        w.writeheader()
        w.writerows(key)
    with zipfile.ZipFile(H / "for_judge_human.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HF.iterdir()):
            z.write(p, f"for_judge/{p.name}")
    print(f"human check: T {len(t)}, L {len(l_pick)}, pages {n_pages}")


def summarize_human(filled, human):
    J = load_filled(filled)
    K = list(csv.DictReader(open(OUT / "KEY_d640.csv", encoding="utf-8")))
    HK = list(csv.DictReader(open(OUT / "human_check/KEY_human.csv", encoding="utf-8")))
    Hj = {r["id"]: r["judgement"].strip().upper() for r in csv.DictReader(open(human, encoding="utf-8"))}
    lab = {i: r["judgement"].strip().upper() for i, r in J.items()}
    human_of = {k["d_id"]: Hj.get(k["id"], "") for k in HK}
    corrected = dict(lab)
    for d_id, h in human_of.items():
        if lab.get(d_id) == "T" and h in ("T", "L", "A"):
            corrected[d_id] = h  # Claude's T replaced by the human judgement
    md = [f"人の判定：{human}（未判定 {sum(v not in ('T', 'L', 'A') for v in human_of.values())} 本）\n"]
    for g in ("T", "L"):
        kk = [k for k in HK if k["claude"] == g]
        c = Counter(Hj.get(k["id"]) for k in kk)
        md.append(f"- Claude が {g} とした {len(kk)} 本：人の判定 T {c['T']}・L {c['L']}・A {c['A']}、一致 {c[g]}/{len(kk)}")
    md += [""] + tables(K, corrected, "人の確認を反映した判定（Claude の T を人の判定で置き換え）")
    (OUT / "summary_human.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "summarize":
        summarize(sys.argv[2])
    elif cmd == "make_human_check":
        make_human_check(sys.argv[2])
    elif cmd == "summarize_human":
        summarize_human(sys.argv[2], sys.argv[3])
