"""Two CPU checks (the user's request of 12/17), from the existing models and logs:

1. loss: the training loss of the 50-image test (memorize50/runs/iii500/loss.csv, 2e-5, 10K) against the end of
   (iii) 500's own training (outputs/swiftsketch_runs_3000/cond_iii/diffusion/loss.csv, 3,000 images): the mean of
   loss.csv (L1_points + LPIPS of the training batches: t uniform over 0..49, 10 % unconditional) over windows of
   500 steps, the slope over the last 2,000 steps (per 1,000); and the per-t loss of the 150 training samples
   (memorize50_lr1e-4's tloss: the model in eval mode, the same noise at every step) at step 0 ((iii) 500 itself,
   tloss/iii500_s0.json) and 10K of the 2e-5 run (tloss_lr2e-5/iii500_s10000.json), by bands of t.

2. probe: one prediction of S^0 from the noised teacher. The teacher V2's n-stroke SVG (n = 16, 24, 32) of opt120
   and of mem50, in the training order (stroke_index_parts.training_order: contour_and_attn) and normalized as
   ncond.data_n; noised with q_sample at t in TS of the 50-step schedule (memorize50.noise_for(image, n, t): the
   same noise for every model); S^0 = pred_xstart of p_mean_variance with no guidance (the conditional model) and
   with guidance 2.5 (the CFG wrapper); no refinement. Models: (iii) 500 (cond_iii milestones 10K) and the 50-image
   run at 10K. F1's diffusion is the same file as (iii) 500's (checked), so F1 without refinement is (iii) 500;
   as a reference only, (iii) 500's S^0 through F1's refinement ("F1_refined"). Sketches on this host's disk
   (LOCAL), scores (data_scale.measure_job: R_elem 4 px, eyes / nose at 4 px, eyes / nose strokes) ->
   OUT/scores.csv; retention against the teacher V2 (data_scale's teacher.csv, the same images and n).

    loss | probe | score | report | publish
OUT = outputs/swiftsketch_eval/denoise_probe. CPU: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10.
"""

import csv
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_scale as ds  # noqa: E402

m, trs = ds.m, ds.trs
OUT = trs.EV / "denoise_probe"
LOCAL = Path(os.environ.get("DP_LOCAL", "/tmp/takei_denoise_probe"))
MEM = trs.EV / "memorize50"
LR = trs.EV / "memorize50_lr1e-4"
LOSS_50 = MEM / "runs/iii500/loss.csv"
LOSS_III = m.R3 / "cond_iii/diffusion/loss.csv"
MODELS = {"iii500": m.R3 / "cond_iii/milestones/model000010000.pt", "n50_10K": MEM / "runs/iii500/model000010000.pt"}
F1_SPEC = trs.EXTRA_SPEC["F1"]
TS = (0, 1, 5, 11, 25, 40)
GUIDES = ("none", "2.5")
SETS = ("mem50", "opt120")
NS = (16, 24, 32)
BATCH = 24
BANDS = ((0, 4), (5, 14), (15, 29), (30, 49))


# ---------------------------------------------------------------- 1. loss

def windows(rows, width=500):
    """{end step: mean loss over (end - width, end]} for ends every width"""
    last = max(int(r["step"]) for r in rows)
    out = {}
    for end in range(width, last + 1, width):
        v = [float(r["loss"]) for r in rows if end - width < int(r["step"]) <= end]
        if v:
            out[end] = float(np.mean(v))
    return out


def slope(rows, span=2000):
    """least squares slope of loss per 1,000 steps over the last span steps"""
    last = max(int(r["step"]) for r in rows)
    pts = [(int(r["step"]), float(r["loss"])) for r in rows if int(r["step"]) > last - span]
    x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    return float(np.polyfit(x / 1000, y, 1)[0])


def band_means(path):
    t = json.loads(Path(path).read_text())["t"]
    return {b: {k: float(np.mean([t[str(i)][k] for i in range(b[0], b[1] + 1)])) for k in ("loss", "L1_points", "LPIPS")}
            for b in BANDS}


def loss():
    OUT.mkdir(parents=True, exist_ok=True)
    r50 = list(csv.DictReader(LOSS_50.open(newline="")))
    riii = list(csv.DictReader(LOSS_III.open(newline="")))
    w50, wiii = windows(r50), windows(riii)
    out = {"w50": w50, "wiii": wiii, "slope50": slope(r50), "slopeiii": slope(riii),
           "tloss_s0": {f"{a}-{b}": v for (a, b), v in band_means(LR / "tloss/iii500_s0.json").items()},
           "tloss_s10000": {f"{a}-{b}": v for (a, b), v in band_means(LR / "tloss_lr2e-5/iii500_s10000.json").items()}}
    for s in (1000, 2000, 3000, 5000):
        p = LR / "tloss_lr2e-5" / f"iii500_s{s}.json"
        if p.exists():
            out[f"tloss_s{s}"] = {f"{a}-{b}": v for (a, b), v in band_means(p).items()}
    (OUT / "loss.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("slope50", "slopeiii")}))
    return 0


# ---------------------------------------------------------------- 2. probe

def rows_of(name):
    return ds.eval_rows(name)


def teacher_points(name, c, f, n, args):
    """the teacher's strokes in the training order, normalized as data_n (n, 4, 2)"""
    import stroke_index_parts as sip
    import utils.sketch_utils as su
    from ncond.data_n import normalize_control_points

    image_set = ds.ref_set(name)
    svg = trs.teacher_svg(image_set, "teacher_V2", c, f, n)
    cp, size = su.extract_control_points_from_svg(svg)
    order = sip.training_order(svg, sip.npz_for(image_set, "teacher_V2", c, f))
    return normalize_control_points(cp[order] * (args.canvas_width / size), args.canvas_width, args.scaling_factor)


def out_dir(model, guide, t, name):
    return LOCAL / model / f"g{guide}" / f"t{t}" / name


def probe():
    import torch

    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as su
    from ncond.generate_n import FEATURES_KEY, Sampler, load, write_sketch
    from swiftsketch_final_eval import redraw

    f1 = json.loads(F1_SPEC.read_text())
    assert Path(f1["diffusion"]) == MODELS["iii500"], f1
    f1_refine = load(f1["refine"])[1]
    meta = {}
    for model, path in MODELS.items():
        cfg = Sampler(str(path), "", 2.5)  # .model: the CFG wrapper; .model.model: the conditional model
        args, diff = cfg.args, cfg.diffusion
        meta["noise_std"] = {t: float(np.sqrt(1 - diff.alphas_cumprod[t])) for t in TS}
        for name in SETS:
            rows = rows_of(name)
            root = trs.data_root(ds.ref_set(name))
            feats_all = [su.load_entry(str(root / c / f))[FEATURES_KEY] for c, f in rows]
            for n in NS:
                x0_all = [teacher_points(name, c, f, n, args) for c, f in rows]
                for t in TS:
                    targets = {(g, mm): [out_dir(mm, g, t, name) / c / Path(f).stem / f"n{n}.svg" for c, f in rows]
                               for g in GUIDES for mm in ((model, "F1_refined") if model == "iii500" else (model,))}
                    if all(p.with_name(f"n{n}_w5.png").exists() for ps in targets.values() for p in ps):
                        continue
                    for k in range(0, len(rows), BATCH):
                        part = range(k, min(k + BATCH, len(rows)))
                        x0 = torch.stack([x0_all[i] for i in part]).float()
                        noise = torch.stack([m.noise_for(i, n, t, x0.shape[1:]) for i in part])
                        feats = torch.stack([feats_all[i] for i in part])
                        tt = torch.full((len(part),), t, dtype=torch.long)
                        with torch.no_grad():
                            xt = diff.q_sample(x0, tt, noise=noise)
                            for g in GUIDES:
                                if g == "none":
                                    out = diff.p_mean_variance(cfg.model.model, xt, tt, clip_denoised=False,
                                                               image_features=feats, scale=None)
                                else:
                                    out = diff.p_mean_variance(cfg.model, xt, tt, clip_denoised=False,
                                                               image_features=feats,
                                                               scale=torch.full((len(part),), float(g)))
                                pred = out["pred_xstart"]
                                preds = {model: pred}
                                if model == "iii500":
                                    preds["F1_refined"] = f1_refine(x=pred, timesteps=torch.zeros_like(tt),
                                                                    image_features=feats)
                                for mm, p in preds.items():
                                    for q, path in zip(p, targets[(g, mm)][k:k + BATCH]):
                                        write_sketch(q, args, path)
                    for (g, mm) in targets:
                        redraw(out_dir(mm, g, t, name), rows, f"n{n}")
                    print(f"{model} {name} n={n} t={t}", flush=True)
    (OUT / "probe_meta.json").write_text(json.dumps(meta, indent=1))
    return 0


def score(workers=8):
    os.chdir(m.REPO)
    jobs = []
    for model in (*MODELS, "F1_refined"):
        for g in GUIDES:
            for t in TS:
                for name in SETS:
                    d = out_dir(model, g, t, name)
                    for c, f in rows_of(name):
                        s = Path(f).stem
                        for n in NS:
                            jobs.append(((model, g, t), (name, c, s, n, str(d / c / s / f"n{n}_w5.png"),
                                                         str(d / c / s / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(ds.measure_job, [j for _, j in jobs], chunksize=8))
    out = [{"model": k[0], "guidance": k[1], "t": k[2], **r} for (k, _), r in zip(jobs, rows)]
    ds.write_rows(OUT / "scores.csv", out)
    print(f"{len(out)} rows -> {OUT / 'scores.csv'}")
    return 0


# ---------------------------------------------------------------- report

NAMES = {"iii500": "(iii) 500", "n50_10K": "50 枚 10K", "F1_refined": "(iii) 500 + F1 の精製（参考）"}


def report():
    lo = json.loads((OUT / "loss.json").read_text())
    md = ["# 50 枚の試験の損失と、1 回の復元で目が残るか", "",
          "tools/denoise_probe.py。既存のモデルとログから CPU で。", "",
          "## 1. 学習の損失", "",
          "loss.csv（学習のバッチ：t は 0〜49 から一様、10 % は条件なし）の 500 ステップごとの平均。"
          "(iii) 500 は 3,000 枚での自身の学習（450K の重みから 10K）。", "",
          "| step | 50 枚（2e-5） | (iii) 500 の学習（3,000 枚） |", "|---|---|---|"]
    for s in (500, 1000, 2000, 3000, 5000, 7500, 10000):
        a, b = lo["w50"].get(str(s)), lo["wiii"].get(str(s))
        md.append(f"| {s / 1000:g}K | " + " | ".join(f"{x:.3f}" if x is not None else "" for x in (a, b)) + " |")
    md += ["", f"最後の 2,000 ステップの傾き（1,000 ステップあたり）：50 枚 {lo['slope50']:+.4f}、(iii) 500 {lo['slopeiii']:+.4f}", "",
           "同じ 150 サンプル（50 枚 × n 3 つ）の t ごとの損失（評価モード、同じノイズ、memorize50_lr1e-4 の tloss）"
           "を t の帯で平均。0K は (iii) 500 そのもの。", "",
           "| t | 0K | 1K | 2K | 3K | 5K | 10K |", "|---|---|---|---|---|---|---|"]
    for band in ("0-4", "5-14", "15-29", "30-49"):
        cells = [lo.get(f"tloss_s{s}", {}).get(band, {}).get("loss") for s in (0, 1000, 2000, 3000, 5000, 10000)]
        md.append(f"| {band} | " + " | ".join(f"{c:.3f}" if c is not None else "" for c in cells) + " |")
    md += ["", "L1_points（制御点の L1）だけ：", "", "| t | 0K | 10K |", "|---|---|---|"]
    for band in ("0-4", "5-14", "15-29", "30-49"):
        md.append(f"| {band} | {lo['tloss_s0'][band]['L1_points']:.4f} | {lo['tloss_s10000'][band]['L1_points']:.4f} |")
    p = OUT / "scores.csv"
    if p.exists():
        teacher = {(r["set"], r["sample"], int(r["n"])): r for r in csv.DictReader((ds.OUT / "scores/teacher.csv").open())}
        rows = list(csv.DictReader(p.open(newline="")))
        meta = json.loads((OUT / "probe_meta.json").read_text())
        table = []
        for name in SETS:
            for model in (*MODELS, "F1_refined"):
                for g in GUIDES:
                    for t in TS:
                        sel = [r for r in rows if r["set"] == name and r["model"] == model and r["guidance"] == g
                               and int(r["t"]) == t]
                        out = ds.summarize_rows(sel, teacher, {r["sample"] for r in sel})
                        table.append({"set": name, "model": model, "guidance": g, "t": t,
                                      "noise_std": meta["noise_std"][str(t)], **out})
        ds.write_rows(OUT / "table.csv", table)
        md += ["", "## 2. 1 回の復元（教師 V2 の線にノイズ → Ŝ⁰、精製なし、n = 16・24・32 をまとめる）", "",
               "保持率 = 生徒 ÷ 教師 V2（同じ画像・n）。目の本数比 = 目に割り当てた線の平均 ÷ 教師。目 ≥ 1 = 目の線が 1 本"
               "以上ある画像の割合（教師は mem50 0.67・opt120 0.69 前後）。ノイズは学習の正規化（±2）の座標での標準偏差。", ""]
        for name in SETS:
            for g in GUIDES:
                md += [f"### {('mem50（50 枚の試験の学習画像）' if name == 'mem50' else 'opt120')}、guidance "
                       f"{'なし' if g == 'none' else g}", "",
                       "| モデル | t（σ） | R_elem | eyes | nose | 目の本数比 | 目 ≥ 1 |", "|---|---|---|---|---|---|---|"]
                for e in table:
                    if e["set"] == name and e["guidance"] == g:
                        md.append(f"| {NAMES[e['model']]} | {e['t']}（{e['noise_std']:.3f}） | {e['R_elem_4']:.2f} | "
                                  f"{e['eyes']:.2f} | {e['nose']:.2f} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} |")
                md.append("")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print(OUT / "report.md")
    return 0


def publish():
    dst = OUT / "sketches"
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--no-links", f"{LOCAL}/", f"{dst}/"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit({"loss": loss, "probe": probe, "score": score, "report": report, "publish": publish}[sys.argv[1]]())
