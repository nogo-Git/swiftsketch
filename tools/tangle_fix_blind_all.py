"""Task 7: judge every straddling stroke of the task-6 runs (blind), then count real tangles.

  python tools/tangle_fix_blind_all.py build
      Strokes (final shape, svg_logs/svg_iter2000.svg, optimization frame) of the 4
      conditions x 30 images:
        - every stroke flagged by (a) r2, d = 6 px;
        - per condition, CONTROL_K random strokes NOT flagged by r2 (seed 20261106).
      Rows are shuffled (seed 20261106) and numbered c001...; each row shows the input,
      the part contours, the whole sketch (stroke red) and a zoom (the stroke's bounding
      box enlarged 1.5x, input image with the stroke). Headings show only the number and
      the class.
      Writes  analysis/blind_all/for_judge/page*.png, judge_all.csv (id, cls, judgement,
              note; blank) and, outside for_judge/, analysis/blind_all/KEY_all.csv.
  python tools/tangle_fix_blind_all.py summarize [JUDGE_CSV [OUT_DIR]]
      Default JUDGE_CSV = for_judge/judge_all.csv (filled by the judge). Writes
      analysis/blind_all/summary.md and per_image_T.csv:
        - real tangles (T) per image and condition, and the upper bound T + A, counted
          over the r2-flagged strokes;
        - condition - v2: mean, paired Wilcoxon p, 95% bootstrap interval over images
          (10,000 resamples, seed 20261106);
        - by class, and the 5 lion images without leg strokes vs the other 25;
        - metric precision: share of T among r2-flagged strokes and among turn-flagged
          strokes (by condition), and among the control strokes;
        - agreement with the previous 60 (judge_blind_claudeB.csv), 3 classes.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tangle_common  # noqa: E402
from tangle_common import TEACHER, cache_dir_for, draw_contours, load_instances, parse_svg, point_dists, sample_bezier, straddle  # noqa: E402
from tangle_figures import opt_frame_image  # noqa: E402
from tangle_measure import fit_transform  # noqa: E402

tangle_common.EXCLUSIVE = True
F = ROOT / "outputs/tangle_fix"
AN = F / "analysis"
OUT = AN / "blind_all"
JUDGE_DIR = OUT / "for_judge"
CONDS = ["v2", "cov_inst", "orient_init", "cov_orient"]
SEED = 20261106
CONTROL_K = 20
TURN_TH = 3.0
T = 280
ROWS = 10
B = 10000


def selection():
    return [l.split()[:2] for l in open(F / "selection.txt") if l.strip() and not l.startswith("#")]


def run_dir(c, cls, s):
    return F / "runs" / c / cls / s / f"{s}_16_strokes_{c}_s0"


def final_state(c, cls, s, insts):
    rd = run_dir(c, cls, s)
    cp = parse_svg(open(rd / "svg_logs/svg_iter2000.svg").read())
    A, _, _ = fit_transform(cp, parse_svg(open(rd / "final_svg.svg").read()))
    pts = sample_bezier(cp)
    f, _ = straddle(insts, point_dists(insts, pts), 6)
    seg = np.diff(pts, axis=1)
    ang = np.arctan2(seg[..., 1], seg[..., 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(ang, axis=1)))).sum(axis=1)
    return cp, f, turn, A


def previous_ids():
    key = AN / "blind/KEY_conditions_do_not_open_before_judging.csv"
    return {(r["cond"], r["sample"], int(r["stroke"])): r["id"] for r in csv.DictReader(open(key))}


def font(size=15):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def zoom(img, pts):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0, 32.0) * 1.5 / 2
    box = (cx - half, cy - half, cx + half, cy + half)
    crop = Image.new("RGB", (int(2 * half) + 1, int(2 * half) + 1), "white")
    bx = [int(round(v)) for v in box]
    ix0, iy0 = max(bx[0], 0), max(bx[1], 0)  # only the part inside the image; outside stays white
    ix1, iy1 = min(bx[2], img.width), min(bx[3], img.height)
    if ix1 > ix0 and iy1 > iy0:
        crop.paste(img.crop((ix0, iy0, ix1, iy1)), (ix0 - bx[0], iy0 - bx[1]))
    crop = crop.resize((T, T), Image.BILINEAR)
    s = T / (2 * half)
    ImageDraw.Draw(crop).line([((p[0] - box[0]) * s, (p[1] - box[1]) * s) for p in pts], fill=(220, 20, 20), width=3)
    return crop


def build():
    rng = np.random.default_rng(SEED)
    prev = previous_ids()
    items = []
    cache = {}
    for cls, s in selection():
        npz = np.load(TEACHER / f"data/{cls}/{s}.npz")
        insts = load_instances(cache_dir_for(cls, s), npz["mask"])
        for c in CONDS:
            cp, f, turn, A = final_state(c, cls, s, insts)
            cache[(c, s)] = (cls, insts, cp, f, turn, A)
            for k in np.nonzero(f)[0]:
                items.append(dict(cond=c, cls=cls, sample=s, stroke=int(k), kind="r2", r2=True,
                                  turn_flag=bool(turn[k] >= TURN_TH), turn=float(turn[k])))
    for c in CONDS:  # controls: strokes not flagged by r2
        cand = [(s, k) for (cc, s), (cls, _, cp, f, turn, _) in sorted(cache.items()) if cc == c
                for k in np.nonzero(~f)[0]]
        for i in rng.choice(len(cand), size=min(CONTROL_K, len(cand)), replace=False):
            s, k = cand[i]
            cls, _, _, _, turn, _ = cache[(c, s)]
            items.append(dict(cond=c, cls=cls, sample=s, stroke=int(k), kind="control", r2=False,
                              turn_flag=False, turn=float(turn[k])))
    order = rng.permutation(len(items))
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    rows_img, key, judge = [], [], []
    fnt = font()
    for j, i in enumerate(order, 1):
        it = items[i]
        cid = f"c{j:03d}"
        cls, insts, cp, f, turn, A = cache[(it["cond"], it["sample"])]
        key.append(dict(id=cid, cond=it["cond"], sample=it["sample"], stroke=it["stroke"], kind=it["kind"],
                        r2=it["r2"], turn_flag=it["turn_flag"], turn=round(it["turn"], 3),
                        prev_id=prev.get((it["cond"], it["sample"], it["stroke"]), "")))
        judge.append(dict(id=cid, cls=cls, judgement="", note=""))
        img = opt_frame_image(Image.open(run_dir(it["cond"], cls, it["sample"]) / "input.png").convert("RGB"), A)
        pts_all = sample_bezier(cp, 64)
        pts = pts_all[it["stroke"]]
        cont = Image.blend(draw_contours(insts), Image.new("RGB", (512, 512), "white"), 0.2)
        sk = Image.blend(img, Image.new("RGB", img.size, "white"), 0.65)
        d = ImageDraw.Draw(sk)
        for kk in range(len(cp)):
            if kk != it["stroke"]:
                d.line([tuple(p) for p in pts_all[kk]], fill=(0, 0, 0), width=2)
        d.line([tuple(p) for p in pts], fill=(220, 20, 20), width=5)
        row = Image.new("RGB", (4 * T, T + 24), "white")
        for q, im in enumerate((img.resize((T, T)), cont.resize((T, T)), sk.resize((T, T)), zoom(img, pts))):
            row.paste(im, (q * T, 24))
        ImageDraw.Draw(row).text((4, 4), f"{cid}  {cls}", fill=(0, 0, 0), font=fnt)
        rows_img.append(row)
    n_pages = (len(rows_img) + ROWS - 1) // ROWS
    for p in range(n_pages):
        page = Image.new("RGB", (4 * T, (T + 24) * ROWS + 30), "white")
        for r, im in enumerate(rows_img[p * ROWS:(p + 1) * ROWS]):
            page.paste(im, (0, 30 + r * (T + 24)))
        ImageDraw.Draw(page).text((4, 6), f"page {p + 1} / {n_pages}   columns: input | part contours | "
                                          "sketch (stroke in red) | zoom (bbox x1.5)", fill=(0, 0, 0), font=fnt)
        page.save(JUDGE_DIR / f"page{p + 1:02d}.png")
    with open(JUDGE_DIR / "judge_all.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["id", "cls", "judgement", "note"])
        w.writeheader()
        w.writerows(judge)
    with open(OUT / "KEY_all.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(key[0]))
        w.writeheader()
        w.writerows(key)
    n_r2 = sum(it["kind"] == "r2" for it in items)
    print(f"strokes: r2 {n_r2}, control {len(items) - n_r2}, total {len(items)}, pages {n_pages}")


# ------------------------------------------------------------------ summarize
def boot_ci(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summarize(judge_csv=None, out_dir=None):
    judge_csv = Path(judge_csv) if judge_csv else JUDGE_DIR / "judge_all.csv"
    out_dir = Path(out_dir) if out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    J = {r["id"]: r["judgement"].strip().upper() for r in csv.DictReader(open(judge_csv, encoding="utf-8"))}
    K = list(csv.DictReader(open(OUT / "KEY_all.csv", encoding="utf-8")))
    missing = [k["id"] for k in K if J.get(k["id"], "") not in ("T", "L", "A")]
    if missing:
        print(f"WARNING: {len(missing)} strokes without a T/L/A judgement, e.g. {missing[:5]}")
    legs = {}
    for r in csv.DictReader(open(AN / "per_image.csv")):
        if r["cond"] == "v2":
            legs[r["sample"]] = int(r["legs_strokes"])
    samples = [s for _, s in selection()]
    cls_of = dict((s, c) for c, s in selection())
    cnt = {c: {s: Counter() for s in samples} for c in CONDS}
    for k in K:
        if k["kind"] == "r2":
            cnt[k["cond"]][k["sample"]][J.get(k["id"], "")] += 1
    rows = []
    for c in CONDS:
        for s in samples:
            rows.append(dict(cond=c, sample=s, cls=cls_of[s], legs_strokes=legs.get(s, ""),
                             T=cnt[c][s]["T"], TA=cnt[c][s]["T"] + cnt[c][s]["A"], r2=sum(cnt[c][s].values())))
    with open(out_dir / "per_image_T.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    val = {(r["cond"], r["sample"]): r for r in rows}
    rng = np.random.default_rng(SEED)
    md = [f"判定：{judge_csv}（未判定 {len(missing)} 本）\n",
          "## 本物の絡まり（r2 で拾った線のうち T）本/画像\n"]

    def block(subset, title):
        out = [f"### {title}（{len(subset)} 枚）\n",
               "| 条件 | T 本/画像 | T+A（上限） | r2 本/画像 | 差 T（条件 − v2） | Wilcoxon p | 95% 区間（ブートストラップ） | 差 T+A | p |",
               "|---|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            t = [val[(c, s)]["T"] for s in subset]
            ta = [val[(c, s)]["TA"] for s in subset]
            r2 = [val[(c, s)]["r2"] for s in subset]
            if c == "v2" or len(subset) < 2:
                out.append(f"| {c} | {st.mean(t):.2f} | {st.mean(ta):.2f} | {st.mean(r2):.2f} | — | — | — | — | — |")
                continue
            d = [val[(c, s)]["T"] - val[("v2", s)]["T"] for s in subset]
            da = [val[(c, s)]["TA"] - val[("v2", s)]["TA"] for s in subset]
            p = wilcoxon(d).pvalue if any(x != 0 for x in d) else 1.0
            pa = wilcoxon(da).pvalue if any(x != 0 for x in da) else 1.0
            lo, hi = boot_ci(d, rng)
            out.append(f"| {c} | {st.mean(t):.2f} | {st.mean(ta):.2f} | {st.mean(r2):.2f} | {st.mean(d):+.2f} | {p:.3g} | "
                       f"[{lo:+.2f}, {hi:+.2f}] | {st.mean(da):+.2f} | {pa:.3g} |")
        return out
    md += block(samples, "全体")
    for cl in ("lion", "elephant", "dog"):
        md += [""] + block([s for s in samples if cls_of[s] == cl], cl)
    md += [""] + block([s for s in samples if legs.get(s) == 0], "脚・足先が 0 本の画像（lion の 5 枚）")
    md += [""] + block([s for s in samples if legs.get(s, 1) != 0], "残りの画像")
    # precision of the metrics
    md += ["\n## 指標の精度（拾った線のうち T の割合）\n",
           "| 条件 | r2 で拾った線：T / 全体 | turn 版で拾った線：T / 全体 | 比較用（r2 で拾わなかった線）：T / 全体 | 比較用：T+A |",
           "|---|---|---|---|---|"]
    for c in CONDS + ["全条件"]:
        kk = [k for k in K if c == "全条件" or k["cond"] == c]

        def frac(sel):
            n = len(sel)
            t = sum(J.get(k["id"]) == "T" for k in sel)
            return f"{t} / {n}（{100 * t / n:.0f}%）" if n else "—"
        r2s = [k for k in kk if k["kind"] == "r2"]
        tus = [k for k in r2s if k["turn_flag"] == "True"]
        ctl = [k for k in kk if k["kind"] == "control"]
        ta_c = sum(J.get(k["id"]) in ("T", "A") for k in ctl)
        md.append(f"| {c} | {frac(r2s)} | {frac(tus)} | {frac(ctl)} | {ta_c} / {len(ctl)} |")
    # agreement with the previous 60
    prev = {r["id"]: r["judgement"] for r in csv.DictReader(open(AN / "blind/judge_blind_claudeB.csv", encoding="utf-8"))}
    pairs = [(prev[k["prev_id"]], J.get(k["id"], "")) for k in K if k["prev_id"]]
    agree = sum(a == b for a, b in pairs)
    conf = Counter(pairs)
    md += [f"\n## 前回の 60 本との一致（3 値）\n", f"一致 {agree} / {len(pairs)}（{100 * agree / max(len(pairs), 1):.0f}%）\n",
           "| 前回 \\ 今回 | T | L | A |", "|---|---|---|---|"]
    for a in "TLA":
        md.append(f"| {a} | " + " | ".join(str(conf[(a, b)]) for b in "TLA") + " |")
    # for the conclusion: line amount and P4 of the task-6 table (condition - v2)
    md += ["\n## 参考：作業 6 の線の量と P4（条件 − v2、`analysis/diffs.csv`）\n", "| 条件 | 線の量（骨格の画素） | P4 |", "|---|---|---|"]
    dif = {(r["metric"], r["cond"]): r for r in csv.DictReader(open(AN / "diffs.csv"))}
    for c in CONDS[1:]:
        md.append(f"| {c} | " + " | ".join(f"{float(dif[(m, c)]['mean_diff']):+.3g} (p={float(dif[(m, c)]['p']):.3g})"
                                               for m in ("skel_px", "P4")) + " |")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        summarize(sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
