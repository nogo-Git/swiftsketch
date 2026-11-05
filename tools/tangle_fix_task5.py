"""Task 5: the tangle metric (a') = (a) [revision 2, d = 6] AND u >= theta, where u is the
fraction of the stroke's 64 points farther than e px from the TEED edges.

TEED: outputs/tangle_fix/teed_refs/teed/<cls>/<cls>_<id>_teed.png (tools/tangle_fix_teed.py,
the evaluation recipe), read as tools/measure_edge_prf.load_reference (resized to 512,
1 - v/255 > 0.25), in the npz image frame. Stroke points are moved from the optimization
frame to the npz frame with the per-image fitted transform (tools/tangle_measure.py), so e
is in npz-frame pixels.

1. u for every (a) stroke of measure_r2 (V2 and ControlSketch teachers, n = 16, 24, 32).
2. Grid e in {4, 6}, theta in {0.2, ..., 0.6} against judge/judge_claude.csv (T and L; A
   shown separately): T recall (T with u >= theta) and L exclusion (L with u < theta).
   Choice: the largest min(T recall, L exclusion); ties -> larger mean, then smaller e,
   then smaller theta.
3. r3 frequency table (the chosen e, theta) next to r2.
4. Sheet of the 10 strokes with u closest to theta (5 V2, 5 ControlSketch).
5. Reference variant (added because no (e, theta) separates T from L): (a) AND total
   turning of the stroke (sum of |angle changes| along the 64 points) >= TURN_TH;
   summary_r3_turn.*, borderline_turn.*. Its threshold comes from the same judged
   strokes, so its accuracy there is optimistic.

Outputs: outputs/tangle_fix/task5/ (u.csv, grid.md, grid.csv, summary_r3.md/.csv,
borderline.png, borderline.csv, choice.json)
"""

from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from measure_edge_prf import load_reference  # noqa: E402
from tangle_common import CS_TRAIN, TEACHER, parse_svg, run_dir, sample_bezier  # noqa: E402
from tangle_measure import apply_inverse, fit_transform  # noqa: E402

MEAS = ROOT / "outputs/tangle_check/measure_r2"
JUDGE = ROOT / "outputs/tangle_check/judge/judge_claude.csv"
TEED = ROOT / "outputs/tangle_fix/teed_refs/teed"
OUT = ROOT / "outputs/tangle_fix/task5"
ES = (4, 6)
THETAS = (0.2, 0.3, 0.4, 0.5, 0.6)
TURN_TH = 3.0  # reference variant; chosen on the same 66 judged strokes (T 79%, L excluded 69%)
NS = (16, 24, 32)
CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]


def image_job(args):
    cls, sample, items = args  # items: list of (method, n, stroke)
    npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
    rd16 = run_dir(cls, sample, 16)
    A, _, _ = fit_transform(parse_svg(open(rd16 / "svg_logs/svg_iter2000.svg").read()), parse_svg(str(npz["svg_16s"])))
    E = load_reference(TEED, cls, sample, (512, 512), 0.25)
    if E is None:
        return [], f"no TEED {cls} {sample}"
    dist = distance_transform_edt(~E)
    cs = np.load(CS_TRAIN / f"{cls}/{sample}.npz")
    out = []
    cache = {}
    for method, n, k in items:
        key = (method, n)
        if key not in cache:
            if method == "v2":
                cp = parse_svg(open(run_dir(cls, sample, n) / "svg_logs/svg_iter2000.svg").read())
            else:
                kk = parse_svg(str(cs[f"svg_{n}s"]))
                cp = apply_inverse(A, kk).reshape(kk.shape)
            pts = sample_bezier(cp)  # optimization frame
            q = np.concatenate([pts, np.ones(pts.shape[:2] + (1,))], -1) @ A  # npz frame
            x = np.clip(np.rint(q[..., 0]).astype(int), 0, 511)
            y = np.clip(np.rint(q[..., 1]).astype(int), 0, 511)
            inside = (q[..., 0] >= 0) & (q[..., 0] < 512) & (q[..., 1] >= 0) & (q[..., 1] < 512)
            cache[key] = np.where(inside, dist[y, x], np.inf)
            cache[key + ("pts",)] = pts
        d = cache[key][k]
        pk = cache[key + ("pts",)][k]
        seg = np.diff(pk, axis=0)
        ang = np.arctan2(seg[:, 1], seg[:, 0])
        turn = float(np.abs(np.angle(np.exp(1j * np.diff(ang)))).sum())
        straight = float(np.linalg.norm(pk[-1] - pk[0]) / max(np.linalg.norm(seg, axis=1).sum(), 1e-9))
        out.append(dict(method=method, cls=cls, sample=sample, n=n, stroke=k,
                        **{f"u_e{e}": float((d > e).mean()) for e in ES}, turn=turn, straight=straight))
    return out, None


def load_measure():
    recs = {}
    for m in ("v2", "cs"):
        for n in NS:
            for line in open(MEAS / f"{m}_n{n}.jsonl"):
                r = json.loads(line)
                recs[(m, n, r["cls"], r["sample"])] = r
    return recs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = load_measure()
    per_img = {}
    for (m, n, cls, s), r in recs.items():
        for k in r["d6"]["straddle_ids"]:
            per_img.setdefault((cls, s), []).append((m, n, k))
    jobs = [(c, s, it) for (c, s), it in sorted(per_img.items())]
    rows, errs = [], []
    with Pool(12) as pool:
        for out, err in pool.imap_unordered(image_job, jobs, chunksize=4):
            rows += out
            if err:
                errs.append(err)
    rows.sort(key=lambda r: (r["method"], r["cls"], r["sample"], r["n"], r["stroke"]))
    with open(OUT / "u.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    U = {(r["method"], r["cls"], r["sample"], r["n"], r["stroke"]): r for r in rows}
    # 2. grid against the Claude judgement
    judge = list(csv.DictReader(open(JUDGE)))
    for j in judge:
        j["u"] = U[(j["method"], j["cls"], j["sample"], int(j["n"]), int(j["stroke"]))]
    grid = []
    for e in ES:
        for th in THETAS:
            g = dict(e=e, theta=th)
            for lab in ("T", "L", "A"):
                for m in ("v2", "cs", "all"):
                    jj = [j for j in judge if j["judgement"] == lab and (m == "all" or j["method"] == m)]
                    g[f"{lab}_{m}_n"] = len(jj)
                    g[f"{lab}_{m}_flag"] = sum(j["u"][f"u_e{e}"] >= th for j in jj)
            g["T_recall"] = g["T_all_flag"] / max(g["T_all_n"], 1)
            g["L_excl"] = 1 - g["L_all_flag"] / max(g["L_all_n"], 1)
            grid.append(g)
    best = max(grid, key=lambda g: (min(g["T_recall"], g["L_excl"]), g["T_recall"] + g["L_excl"], -g["e"], -g["theta"]))
    with open(OUT / "grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    md = ["| e (px) | θ | T 再現率（T 14 本のうち (a')） | L 除外率（L 52 本のうち (a') でない） | "
          "T→(a') / T→除外 | L→(a') / L→除外 | A→(a') / A→除外（V2 9・CS 5） |",
          "|---|---|---|---|---|---|---|"]
    for g in grid:
        mark = " **（選択）**" if g is best else ""
        md.append(f"| {g['e']} | {g['theta']}{mark} | {100 * g['T_recall']:.0f}% | {100 * g['L_excl']:.0f}% | "
                  f"{g['T_all_flag']} / {g['T_all_n'] - g['T_all_flag']} | {g['L_all_flag']} / {g['L_all_n'] - g['L_all_flag']} | "
                  f"V2 {g['A_v2_flag']}/{g['A_v2_n'] - g['A_v2_flag']}・CS {g['A_cs_flag']}/{g['A_cs_n'] - g['A_cs_flag']} |")
    md.append("\nL の内訳（選択した組）：V2 の L "
              f"{best['L_v2_n']} 本のうち (a') {best['L_v2_flag']}、CS の L {best['L_cs_n']} 本のうち (a') {best['L_cs_flag']}")
    ukey = "u_e%d" % best["e"]
    md.append("\nA の判定（選択した組）：" + "; ".join(
        "%s u=%.2f → %s" % (j["id"], j["u"][ukey], "(a')" if j["u"][ukey] >= best["theta"] else "除外")
        for j in judge if j["judgement"] == "A"))
    (OUT / "grid.md").write_text("\n".join(md) + "\n")
    choice = dict(e=best["e"], theta=best["theta"], T_recall=best["T_recall"], L_excl=best["L_excl"],
                  rule="max min(T recall, L exclusion); ties: larger sum, smaller e, smaller theta")
    (OUT / "choice.json").write_text(json.dumps(choice, indent=1))
    e, th = best["e"], best["theta"]
    variants = [("r3", f"u_e{e}", th, f"(a') = (a) r2 d=6 かつ u ≥ {th}（e = {e} px）", "")]
    variants.append(("r3turn", "turn", TURN_TH, f"参考：(a) r2 d=6 かつ 曲がりの合計 turn ≥ {TURN_TH} rad", "_turn"))
    for tag, key, thr, title, suf in variants:
        r3_table(recs, U, key, thr, title, suf)
        border = []
        for m in ("v2", "cs"):
            rr = sorted([r for r in rows if r["method"] == m], key=lambda r: (abs(r[key] - thr), r["sample"], r["n"], r["stroke"]))
            border += rr[:5]
        with open(OUT / f"borderline{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(border[0]))
            w.writeheader()
            w.writerows(border)
        borderline_sheet(border, key, thr, suf)
    print("errors", errs[:3], len(errs))
    print((OUT / "grid.md").read_text())


def r3_table(recs, U, key, th, title, suf):
    table = []
    for n in NS:
        for cls in CLASSES + ["all"]:
            row = dict(n=n, cls=cls)
            for m in ("v2", "cs"):
                rr = [r for (mm, nn, c, s), r in recs.items() if mm == m and nn == n and (cls == "all" or c == cls)]
                S = sum(r["n_strokes"] for r in rr)
                a2 = [len(r["d6"]["straddle_ids"]) for r in rr]
                a3 = [sum(U[(m, r["cls"], r["sample"], n, k)][key] >= th for k in r["d6"]["straddle_ids"]) for r in rr]
                row.update({f"{m}_r2_strokes": sum(a2) / S, f"{m}_r2_images": np.mean([v > 0 for v in a2]),
                            f"{m}_r3_strokes": sum(a3) / S, f"{m}_r3_images": np.mean([v > 0 for v in a3]),
                            f"{m}_r3_per_image": float(np.mean(a3))})
            table.append(row)
    with open(OUT / f"summary_r3{suf}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    p = lambda v: f"{100 * v:.1f}"  # noqa: E731
    md = [f"{title}。値はストローク % / 1 本以上ある画像 %\n",
          "| クラス | n | V2 r2 | V2 r3 | CS r2 | CS r3 | V2 r3 本/画像 | CS r3 本/画像 |", "|---|---|---|---|---|---|---|---|"]
    for cls in CLASSES + ["all"]:
        for n in NS:
            r = next(t for t in table if t["n"] == n and t["cls"] == cls)
            md.append(f"| {cls} | {n} | {p(r['v2_r2_strokes'])} / {p(r['v2_r2_images'])} | {p(r['v2_r3_strokes'])} / {p(r['v2_r3_images'])} | "
                      f"{p(r['cs_r2_strokes'])} / {p(r['cs_r2_images'])} | {p(r['cs_r3_strokes'])} / {p(r['cs_r3_images'])} | "
                      f"{r['v2_r3_per_image']:.2f} | {r['cs_r3_per_image']:.2f} |")
    (OUT / f"summary_r3{suf}.md").write_text("\n".join(md) + "\n")


def borderline_sheet(items, key, th, suf):
    from tangle_judge_sheets import item_image
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    recs = load_measure()
    ims = []
    for i, r in enumerate(items, 1):
        det = recs[(r["method"], r["n"], r["cls"], r["sample"])]["d6"]["straddle_detail"][str(r["stroke"])]
        im, _ = item_image(f"b{i:02d}", r["method"], r["cls"], r["sample"], r["n"], r["stroke"], det)
        teed = load_reference(TEED, r["cls"], r["sample"], (512, 512), 0.25)
        tim = Image.fromarray(np.where(teed, 0, 255).astype(np.uint8)).convert("RGB").resize((300, 300))
        row = Image.new("RGB", (im.width + 300, im.height), "white")
        row.paste(im, (0, 0))
        row.paste(tim, (im.width, im.height - 300))
        ImageDraw.Draw(row).text((im.width + 4, 3), "TEED (npz frame)  %s=%.2f (threshold %s)" % (key, r[key], th),
                                 fill=(0, 0, 0), font=font)
        ims.append(row)
    sheet = Image.new("RGB", (ims[0].width, sum(i.height for i in ims)), "white")
    y = 0
    for im in ims:
        sheet.paste(im, (0, y))
        y += im.height
    sheet.save(OUT / f"borderline{suf}.png")


if __name__ == "__main__":
    main()
