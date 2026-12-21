"""Follow-up checks of eye_zoom_train (CPU, no training; the user's request of 2026-12-22).

1. Why Z draws fewer eye strokes: count the eye strokes three ways on the teacher and on base / C10000 / Z10000
   (x1 and eye2): "cur" (the smallest dilated mask holding most of the stroke's 64 points, as teacher_stroke_spread),
   (a) a stroke with any point in an eye mask dilated by 4 px, (b) a stroke with at least 30 % of its points there.
   With them, the mean arc length (512 px) of the eye strokes (cur and b) and of all strokes. A figure of the
   images where Z lost the most eye strokes against C (teacher / C / Z around the eyes).
2. F1's refinement on the eye2 generations (already moved back by the 64-point inverse) with the original image's
   stored features, scored as eye_zoom_train.score.
3. The 5K -> 10K growth of Z - C in eye retention (eye2), from the existing scores.csv.

Output: outputs/swiftsketch_eval/eye_zoom_train/followup/. Run on npalgpu05 (the CPU of the earlier CPU results).
  python tools/eye_zoom_train_check.py count | refine | score | fig | report   (or: all)
"""
import csv
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_zoom as ez  # noqa: E402
import eye_zoom_train as ezt  # noqa: E402
import train_refine_stages as trs  # noqa: E402

OUT = ezt.OUT / "followup"
NS = ezt.NS
COUNT_MODELS = ("base", "C10000", "Z10000")
REFINE_MODELS = ("base", "C10000", "Z10000")
SHARE_B = 0.3


def items():
    return [(c, Path(f).stem) for c, f in trs.items("heldout")]


def with_eyes():
    return {s for c, s in items() if json.loads((ez.OUT / "warps" / c / f"{s}.json").read_text())["eye"]}


def svg_of(model, cond, c, s, n):
    if model == "teacher":
        return trs.gen_dir("heldout", "teacher_V2") / c / s / f"n{n}_s{trs.SEED}.svg"
    return ezt.OUT / "gen" / model / cond / c / s / f"n{n}.svg"


def arc(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def count_job(job):
    import data_scale as ds
    import teacher_stroke_spread as tss
    import tolerance_strokes as ts

    model, cond, c, s, n = job
    ref = ds._masks(ds.ref_set("opt120"))(c, s)
    eyes = [k for k in ref["contours"] if ts.ALIASES.get(k, k) == "eyes"]
    row = {"model": model, "cond": cond, "class": c, "sample": s, "n": n, "eye_masks": len(eyes)}
    paths = tss.parse_paths(ts.svg_512(svg_of(model, cond, c, s, n).read_text()))
    h, w = ref["shape"]
    union = np.zeros((h, w), bool)
    for k in eyes:
        union |= ref["dilated"][k]
    cur, a, b, len_cur, len_b, len_all = 0, 0, 0, [], [], []
    for segs in paths:
        pts = tss.sample_path(segs)
        lab, _ = tss.assign_stroke(tss.label_points(pts, ref["dilated"], ref["areas"], ref["shape"]), ref["areas"])
        xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        share = float((inside & union[yi, xi]).mean())
        L = arc(pts)
        len_all.append(L)
        if lab in eyes:
            cur += 1
            len_cur.append(L)
        a += share > 0
        if share >= SHARE_B:
            b += 1
            len_b.append(L)
    row.update(k_cur=cur, k_a=int(a), k_b=b, len_cur=";".join(f"{x:.1f}" for x in len_cur),
               len_b=";".join(f"{x:.1f}" for x in len_b), len_all=float(np.mean(len_all)))
    return row


def count(workers=8):
    keep = with_eyes()
    jobs = [("teacher", "-", c, s, n) for c, s in items() if s in keep for n in NS]
    jobs += [(m, cond, c, s, n) for m in COUNT_MODELS for cond in ezt.CONDS for c, s in items() if s in keep for n in NS]
    with Pool(workers) as pool:
        rows = list(pool.imap(count_job, jobs, chunksize=8))
    write(OUT / "counts.csv", rows)
    print(f"count: {len(rows)} rows", flush=True)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_points(svg):
    """(n, 4, 2) control points of a 224 SVG written by write_sketch (one cubic per path)"""
    out = []
    for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg.read_text()):
        out.append(ez.parse_d(d).reshape(4, 2))
    return np.array(out)


def refine():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(8)
    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as su
    from ncond.generate_n import load, write_sketch
    from swiftsketch_final_eval import redraw

    args = load(str(ezt.model_path("base")))[0]
    net = load(str(trs.EXTRA_REFINE["iii500"][1]))[1]
    rows = trs.items("heldout")
    stems = [(c, Path(f).stem) for c, f in rows]
    stored = [torch.as_tensor(su.load_entry(str(trs.data_root("heldout") / c / f))[ez.FEATURES_KEY]) for c, f in rows]
    for m in REFINE_MODELS:
        dst = OUT / "F1" / m / "eye2"
        for n in NS:
            if all((dst / c / s / f"n{n}_w5.png").exists() for c, s in stems):
                continue
            for k in range(0, len(rows), ezt.BATCH):
                pix = np.stack([read_points(svg_of(m, "eye2", c, s, n)) for c, s in stems[k:k + ezt.BATCH]])
                x = ez.to_norm(torch.from_numpy(pix).float(), args)
                with torch.no_grad():
                    y = net(x=x, timesteps=torch.zeros(len(pix), dtype=torch.long),
                            image_features=torch.stack(stored[k:k + ezt.BATCH]))
                for q, (c, s) in zip(y, stems[k:k + ezt.BATCH]):
                    write_sketch(q, args, dst / c / s / f"n{n}.svg")
            redraw(dst, rows, f"n{n}")
            print(f"refine {m} n={n}", flush=True)


def score(workers=8):
    import data_scale as ds

    os.chdir(trs.REPO)
    jobs = []
    for m in REFINE_MODELS:
        d = OUT / "F1" / m / "eye2"
        for c, s in items():
            for n in NS:
                jobs.append(((f"{m}|eye2|F1", "F1"), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"),
                                                    str(d / c / s / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(ez.measure_job, jobs, chunksize=8))
    f4s = {}
    for r in rows:
        key = (r["cond"], int(r["n"]))
        if key not in f4s:
            f4s[key] = ez.f4(OUT / "F1" / r["cond"].split("|")[0] / "eye2", r["n"])
        r["F4"] = f4s[key].get(r["sample"], "")
    ds.write_rows(OUT / "scores_F1.csv", rows)
    print(f"score: {len(rows)} rows", flush=True)


def fig(k=4, n=24):
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_erosion

    import data_scale as ds
    import tolerance_strokes as ts

    rows = list(csv.DictReader((OUT / "counts.csv").open()))
    kc = {(r["model"], r["cond"], r["sample"], r["n"]): int(r["k_cur"]) for r in rows}
    drop = {}
    for r in rows:
        if r["model"] == "Z10000" and r["cond"] == "eye2":
            drop.setdefault((r["class"], r["sample"]), 0)
            drop[(r["class"], r["sample"])] += kc[("C10000", "eye2", r["sample"], r["n"])] - int(r["k_cur"])
    pick = sorted(drop, key=lambda x: -drop[x])[:k]
    tiles = []
    for c, s in pick:
        ref = ds._masks(ds.ref_set("opt120"))(c, s)
        eyes = [e for e in ref["contours"] if ts.ALIASES.get(e, e) == "eyes"]
        union = np.zeros(ref["shape"], bool)
        for e in eyes:
            union |= ref["full"][e]
        ys, xs = np.nonzero(union)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(48, 1.5 * max(xs.max() - xs.min(), ys.max() - ys.min()))
        half = min(half, 256)
        x0 = int(round(min(max(cx - half, 0), 512 - 2 * half)))
        y0 = int(round(min(max(cy - half, 0), 512 - 2 * half)))
        box = (x0, y0, x0 + int(round(2 * half)), y0 + int(round(2 * half)))
        edge = union & ~binary_erosion(union)
        row = []
        for m in ("teacher", "C10000", "Z10000"):
            p = svg_of(m, "eye2", c, s, n)
            png = p.with_name(p.stem + "_w5.png")
            im = Image.open(png).convert("RGB").resize((512, 512))
            a = np.array(im)
            a[edge] = (230, 60, 60)
            row.append(Image.fromarray(a).crop(box).resize((256, 256), Image.NEAREST))
        tiles.append((f"{c}/{s}", row))
    W = Image.new("RGB", (3 * 260, len(tiles) * 280 + 24), "white")
    d = ImageDraw.Draw(W)
    for j, t in enumerate(("teacher", "C 10K (eye x2)", "Z 10K (eye x2)")):
        d.text((j * 260 + 8, 4), t, fill="black")
    for i, (name, row) in enumerate(tiles):
        d.text((8, 24 + i * 280), f"{name}  n={n}", fill="black")
        for j, im in enumerate(row):
            W.paste(im, (j * 260, 40 + i * 280))
    W.save(OUT / f"eye_drop_n{n}.png")
    print("fig:", [p for p in pick], flush=True)


def report():
    import data_scale as ds

    rows = list(csv.DictReader((OUT / "counts.csv").open()))
    md = ["# eye_zoom_train の追加確認（2026-12-22、CPU、学習なし）", "",
          "opt120 の目のある画像、n = 16・24・32。目のマスクは SAM 3、4 px 膨らませたもの。弧長は 512 px で、1 本ごとの平均。", "",
          "## 1. 目のストロークの数え方（1 枚あたりの本数、教師との比）", "",
          "cur：いちばん多く点が入るマスク（今の数え方）。(a)：点が 1 つでも入る。(b)：点の 3 割以上が入る。", "",
          "| モデル・条件 | cur | (a) | (b) | 弧長 cur | 弧長 (b) | 弧長 全体 |", "|---|---|---|---|---|---|---|"]
    t = [r for r in rows if r["model"] == "teacher"]
    tm = {k: np.mean([int(r[k]) for r in t]) for k in ("k_cur", "k_a", "k_b")}

    def lens(sel, k):
        v = [float(x) for r in sel for x in r[k].split(";") if x]
        return np.mean(v) if v else float("nan")

    summary = {}
    for m, cond in (("teacher", "-"), *[(m, c) for c in ezt.CONDS for m in COUNT_MODELS]):
        sel = [r for r in rows if r["model"] == m and r["cond"] == cond]
        v = {k: np.mean([int(r[k]) for r in sel]) for k in ("k_cur", "k_a", "k_b")}
        summary[(m, cond)] = v
        name = "教師" if m == "teacher" else f"{m.replace('10000', ' 10K').replace('base', '(iii) 500')} {cond.replace('eye2', '目 ×2').replace('x1', '×1')}"
        md.append(f"| {name} | {v['k_cur']:.2f}（{v['k_cur'] / tm['k_cur']:.2f}） | {v['k_a']:.2f}（{v['k_a'] / tm['k_a']:.2f}） | "
                  f"{v['k_b']:.2f}（{v['k_b'] / tm['k_b']:.2f}） | {lens(sel, 'len_cur'):.0f} | {lens(sel, 'len_b'):.0f} | "
                  f"{np.mean([float(r['len_all']) for r in sel]):.0f} |")
    md += ["", f"件数：画像×n = {len(t)}。括弧は教師との比（平均どうしの比）。", ""]
    # paired Z - C on eye2
    md += ["Z 10K − C 10K（目 ×2、画像×n で対、ブートストラップ 2,000 回の 95% 区間）：", ""]
    md += ["| 数え方 | 差（本） |", "|---|---|"]
    zc = {}
    for k in ("k_cur", "k_a", "k_b"):
        A = {(r["sample"], r["n"]): int(r[k]) for r in rows if r["model"] == "Z10000" and r["cond"] == "eye2"}
        B = {(r["sample"], r["n"]): int(r[k]) for r in rows if r["model"] == "C10000" and r["cond"] == "eye2"}
        x = np.array([A[i] - B[i] for i in sorted(A)], float)
        lo, hi = boot(x)
        zc[k] = (x.mean(), lo, hi)
        md.append(f"| {k.replace('k_', '')} | {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    md += ["", f"図：`followup/eye_drop_n24.png`（C に対して Z の目の本数（cur）がいちばん減った 4 枚、赤は目のマスクの輪郭）", ""]
    # 2. F1
    md += ["## 2. F1 の精製をかけた場合（目 ×2、64 点の逆変換のあと、元の画像の特徴で）", "",
           "| モデル | 目の本数比 | 目 ≥ 1 | eyes | R_elem | R_out | F4 |", "|---|---|---|---|---|---|---|"]
    f1 = list(csv.DictReader((OUT / "scores_F1.csv").open()))
    raw = list(csv.DictReader((ezt.OUT / "scores.csv").open()))
    teacher = ez.teacher_rows()
    keep = with_eyes()
    for m in REFINE_MODELS:
        label = m.replace("10000", " 10K").replace("base", "(iii) 500")
        for kind, src, key in (("精製なし", raw, f"{m}|eye2"), ("F1", f1, f"{m}|eye2|F1")):
            e = ez.summary_of([r for r in src if r["cond"] == key and r["sample"] in keep], teacher)
            md.append(f"| {label} {kind} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                      f"{e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
    md += ["", "eyes は目の保持率（4 px）。教師の目 ≥ 1 は 0.69。", ""]
    md += ["Z 10K − C 10K（F1 の後、目 ×2、対にした差）：", ""]
    md += ["| 指標 | 差 |", "|---|---|"]
    for col in ("eyes", "R_elem_4"):
        x = paired(f1, "Z10000|eye2|F1", "C10000|eye2|F1", col)
        lo, hi = boot(x)
        md.append(f"| {col} | {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]（{len(x)} 件） |")
    md += [""]
    # 3. growth
    md += ["## 3. 学習の伸び（目 ×2 の目の保持率、既存の scores.csv から）", "",
           "| ステップ | Z | C | Z − C（95% 区間） |", "|---|---|---|---|"]
    for st in ("5000", "10000"):
        z = np.mean([float(r["eyes"]) for r in raw if r["cond"] == f"Z{st}|eye2" and r["eyes"] not in ("", "nan")])
        c = np.mean([float(r["eyes"]) for r in raw if r["cond"] == f"C{st}|eye2" and r["eyes"] not in ("", "nan")])
        x = paired(raw, f"Z{st}|eye2", f"C{st}|eye2", "eyes")
        lo, hi = boot(x)
        md.append(f"| {int(st) // 1000}K | {z:.2f} | {c:.2f} | {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    md += ["", "Z・C の列はサンプル×n の平均（report.md の表は目のある画像の要約なので、わずかに違う）。", ""]
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    json.dump({"zc_counts": zc, "summary": {f"{a}|{b}": v for (a, b), v in summary.items()}},
              (OUT / "summary.json").open("w"), default=float, indent=1)
    print(OUT / "report_tables.md", flush=True)


def paired(rows, a, b, col):
    def get(c):
        return {(r["class"], r["sample"], r["n"]): float(r[col]) for r in rows
                if r["cond"] == c and r[col] not in ("", "nan")}
    A, B = get(a), get(b)
    return np.array([A[k] - B[k] for k in sorted(set(A) & set(B))])


def boot(x, reps=2000):
    r = np.random.default_rng(0)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(reps)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    cmd = sys.argv[1]
    steps = {"count": count, "refine": refine, "score": score, "fig": fig, "report": report}
    for c in (steps if cmd == "all" else [cmd]):
        steps[c]()


if __name__ == "__main__":
    main()
