"""Task 2 of the tangling check: (a) straddle and (b) move along the optimization.

Main: the rerun (outputs/tangle_check/rerun/runs/lion/<s>/<s>_16_strokes_R16_s0/svg_logs),
iterations 0/100/200/300/400/500/750/1000/1500/2000, all measured on the rerun itself.
(b) is relative to the rerun's own iteration 0 (note: svg_iter0 is written after the
first optimizer step, the closest saved state to the initial placement).

Supplementary (no GPU): the same metrics on the svg_logs of the existing V2 teacher runs
(n = 16, every 100 iterations), for the same 10 images and for all 1,200 images.

Metric: revision 2 of tools/tangle_common.py (plural elements only, exclusive straddle).

Outputs in outputs/tangle_check/rerun/analysis/:
  metrics_rerun.csv, onset_rerun.csv, curve_rerun.png, reps_rerun.png, summary.txt
  metrics_teacher10.csv, metrics_teacher_all.csv, onset_teacher_all.csv, curve_teacher.png
"""

from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tangle_common  # noqa: E402
from tangle_common import (TEACHER, cache_dir_for, draw_contours, init_assign, load_instances,  # noqa: E402
                           moves, parse_svg, point_dists, run_dir, sample_bezier, straddle)

tangle_common.EXCLUSIVE = True
ROOT = TEACHER.parent.parent
R = ROOT / "outputs/tangle_check/rerun"
OUT = R / "analysis"
ITERS = [0, 50, 100, 200, 300, 400, 500, 750, 1000, 1500, 2000]
T_ITERS = list(range(0, 2001, 100))
DS = (4, 6, 8)
CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]


def selection():
    return [l.split()[0] for l in open(R / "selection.txt") if l.strip() and not l.startswith("#")]


def rerun_svg(s, it):
    return R / f"runs/lion/{s}/{s}_16_strokes_R16_s0/svg_logs/svg_iter{it}.svg"


def teacher_svg(cls, s, it):
    return run_dir(cls, s, 16) / f"svg_logs/svg_iter{it}.svg"


def trajectory(cls, s, path_fn, iters):
    npz = np.load(TEACHER / f"data/{cls}/{s}.npz")
    insts = load_instances(cache_dir_for(cls, s), npz["mask"])
    cps = {it: parse_svg(open(path_fn(it)).read()) for it in iters}
    Ds = {it: point_dists(insts, sample_bezier(cp)) for it, cp in cps.items()}
    rows, flags = [], {}
    a0 = {d: init_assign(Ds[iters[0]], d) for d in DS}
    for it in iters:
        row = dict(cls=cls, sample=s, iter=it, n_strokes=len(cps[it]))
        for d in DS:
            f, _ = straddle(insts, Ds[it], d)
            mv, _ = moves(insts, a0[d], Ds[it], d)
            row[f"a_d{d}"] = int(f.sum())
            row[f"b_inst_d{d}"] = int((mv == "other_instance").sum())
            row[f"b_elem_d{d}"] = int((mv == "other_element").sum())
            if d == 6:
                flags[it] = (f, mv)
        rows.append(row)
    # onset: for each stroke straddling at the last iteration, the first saved iteration
    # from which it straddles at every later saved iteration
    onset = []
    last = iters[-1]
    for k in np.nonzero(flags[last][0])[0]:
        first = last
        for it in reversed(iters):
            if flags[it][0][k]:
                first = it
            else:
                break
        ever = next(it for it in iters if flags[it][0][k])
        onset.append(dict(cls=cls, sample=s, stroke=int(k), onset=first, first_seen=ever))
    return rows, onset, insts, cps, flags


def _teacher_job(job):
    cls, s = job
    try:
        rows, onset, *_ = trajectory(cls, s, lambda it: teacher_svg(cls, s, it), T_ITERS)
        return rows, onset
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def curve(rows, iters, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("a_d6", "(a) straddling strokes", "#2a78d6"),
              ("b_inst_d6", "(b) moved: other instance, same element", "#eb6834"),
              ("b_elem_d6", "(b) moved: other element", "#1baf7a")]
    samples = sorted({r["sample"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for ax, (key, label, color) in zip(axes, panels):
        M = np.array([[next(r[key] for r in rows if r["sample"] == s and r["iter"] == it) for it in iters]
                      for s in samples], float)
        if len(samples) <= 20:
            for line in M:
                ax.plot(iters, line, color=color, alpha=0.35, lw=1)
        ax.plot(iters, M.mean(0), color=color, lw=2.5, marker="o", ms=5, label="mean")
        ax.axvline(400, color="#888", lw=1, ls="--")
        ax.text(405, ax.get_ylim()[1] * 0.95, "geo weight starts\ndecaying (r=0.2)", fontsize=8,
                color="#555", va="top")
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_xlabel("iteration")
        ax.set_ylabel("strokes per image (n = 16)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(title + "  (thin: each image, thick: mean; d = 6 px)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def reps_figure(reps, path):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    T = 220
    W = T * len(ITERS)
    sheet = Image.new("RGB", (W, (T + 22) * len(reps) + 26), "white")
    dr = ImageDraw.Draw(sheet)
    for j, it in enumerate(ITERS):
        dr.text((T * j + 6, 4), f"iter {it}", fill=(0, 0, 0), font=font)
    for i, (s, insts, cps, flags) in enumerate(reps):
        y = 26 + (T + 22) * i
        dr.text((6, y + 2), f"{s}  red: (a) straddle  blue: (b) other instance  orange: (b) other element",
                fill=(0, 0, 0), font=font)
        base = Image.blend(draw_contours(insts), Image.new("RGB", (512, 512), "white"), 0.65)
        for j, it in enumerate(ITERS):
            img = base.copy()
            d = ImageDraw.Draw(img)
            f, mv = flags[it]
            pts = sample_bezier(cps[it], 64)
            order = sorted(range(len(pts)), key=lambda k: (f[k], mv[k] != "same"))
            for k in order:
                col = ((220, 20, 20) if f[k] else (30, 90, 230) if mv[k] == "other_instance"
                       else (240, 140, 0) if mv[k] == "other_element" else (0, 0, 0))
                d.line([tuple(p) for p in pts[k]], fill=col, width=3 if col != (0, 0, 0) else 2)
            sheet.paste(img.resize((T, T)), (T * j, y + 20))
    sheet.save(path)


def summarize_onset(onset, iters, name):
    lines = [f"[{name}] straddling strokes at the last iteration: {len(onset)}"]
    if not onset:
        return lines
    for key in ("onset", "first_seen"):
        c = {it: sum(o[key] == it for o in onset) for it in iters}
        lines.append(f"  {key}: " + " ".join(f"{it}:{v}" for it, v in c.items() if v))
        early = sum(o[key] == iters[0] for o in onset)
        le400 = sum(0 < o[key] <= 400 for o in onset)
        late = sum(o[key] > 400 for o in onset)
        lines.append(f"  {key}: at iter {iters[0]} {early} ({100 * early / len(onset):.0f}%), "
                     f"(0, 400] {le400} ({100 * le400 / len(onset):.0f}%), "
                     f"> 400 {late} ({100 * late / len(onset):.0f}%)")
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    sel = selection()
    # rerun
    ready = [s for s in sel if all(rerun_svg(s, it).exists() for it in ITERS)]
    summary.append(f"rerun: {len(ready)}/{len(sel)} images with all iterations")
    rows, onset, reps = [], [], []
    for s in ready:
        r, o, insts, cps, flags = trajectory("lion", s, lambda it, s=s: rerun_svg(s, it), ITERS)
        rows += r
        onset += o
        reps.append((s, insts, cps, flags, r[-1]["a_d6"]))
    if rows:
        write_csv(OUT / "metrics_rerun.csv", rows)
        write_csv(OUT / "onset_rerun.csv", onset)
        curve(rows, ITERS, OUT / "curve_rerun.png", f"Rerun, lion, {len(ready)} images, V2 n=16 seed 0")
        # representatives: the 3 with the most straddles at 2000 (ties: name)
        reps.sort(key=lambda x: (-x[4], x[0]))
        reps_figure([x[:4] for x in reps[:3]], OUT / "reps_rerun.png")
        summary.append("representatives: " + " ".join(x[0] for x in reps[:3]))
        for key in ("a_d4", "a_d6", "a_d8", "b_inst_d6", "b_elem_d6"):
            means = [np.mean([r[key] for r in rows if r["iter"] == it]) for it in ITERS]
            summary.append(f"  mean {key}: " + " ".join(f"{it}:{m:.2f}" for it, m in zip(ITERS, means)))
        summary += summarize_onset(onset, ITERS, "rerun d=6")
    # teacher logs, the same 10 images and all 1,200 images
    jobs = [tuple(l.split()[:2]) for l in open(TEACHER / "selection_v2.txt") if l.strip()]
    jobs = [(c, s.replace(".npz", "")) for c, s in jobs]
    with Pool(12) as pool:
        res = pool.map(_teacher_job, jobs)
    trows, tonset, errs = [], [], []
    for job, (r, o) in zip(jobs, res):
        if r is None:
            errs.append(f"{job} {o}")
            continue
        trows += r
        tonset += o
    summary.append(f"teacher logs: {len(jobs) - len(errs)} images, {len(errs)} errors {errs[:3]}")
    write_csv(OUT / "metrics_teacher_all.csv", trows)
    write_csv(OUT / "onset_teacher_all.csv", tonset)
    t10 = [r for r in trows if r["cls"] == "lion" and r["sample"] in sel]
    write_csv(OUT / "metrics_teacher10.csv", t10)
    curve(t10, T_ITERS, OUT / "curve_teacher10.png", "Existing V2 teacher run logs, the same 10 lion images")
    summary += summarize_onset([o for o in tonset if o["cls"] == "lion" and o["sample"] in sel], T_ITERS,
                               "teacher logs, same 10 lion, d=6")
    for cls in CLASSES + ["all"]:
        rr = [r for r in trows if cls == "all" or r["cls"] == cls]
        means = {it: np.mean([r["a_d6"] for r in rr if r["iter"] == it]) for it in T_ITERS}
        bi = {it: np.mean([r["b_inst_d6"] for r in rr if r["iter"] == it]) for it in T_ITERS}
        be = {it: np.mean([r["b_elem_d6"] for r in rr if r["iter"] == it]) for it in T_ITERS}
        summary.append(f"teacher {cls}: mean a_d6 " + " ".join(f"{it}:{means[it]:.2f}" for it in
                                                              (0, 100, 200, 300, 400, 500, 700, 800, 1000, 1500, 2000)))
        summary.append(f"teacher {cls}: mean b_inst_d6 " + " ".join(f"{it}:{bi[it]:.2f}" for it in
                                                                   (0, 200, 400, 600, 800, 1000, 1500, 2000)))
        summary.append(f"teacher {cls}: mean b_elem_d6 " + " ".join(f"{it}:{be[it]:.2f}" for it in
                                                                   (0, 200, 400, 600, 800, 1000, 1500, 2000)))
        summary += summarize_onset([o for o in tonset if cls == "all" or o["cls"] == cls], T_ITERS,
                                   f"teacher logs {cls} d=6")
    for cls in CLASSES:
        curve([r for r in trows if r["cls"] == cls], T_ITERS, OUT / f"curve_teacher_{cls}.png",
              f"Existing V2 teacher run logs, {cls}, 200 images (mean only)")
    (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
