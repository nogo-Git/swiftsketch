"""Guidance on part of the 50 steps only, and when the eyes go during the generation (CPU, no training; the user's
request of 12/17).

Generation: (iii) 500's diffusion (cond_iii milestones 10K) on opt120, n = 16, 24, 32, as train_refine_stages.gen
(seed 0: fixseed(n) per n, list order, batches of 24, 50 steps, no clipping), with the sampling loop written out
(p_sample at t = 49 .. 0, the same draws of noise as p_sample_loop) so that each step can take its own guidance:
    g2.5        2.5 at every step (the setting so far; checked against train_refine_stages' raw_iii500 / iii500 / F1)
    g1.0        no guidance at any step (the conditional model alone, scale None)
    early25     no guidance at t = 49 .. 25 (the noisy half), 2.5 at t = 24 .. 0
    early10     no guidance at t = 49 .. 40, 2.5 at t = 39 .. 0
The final strokes as they are (raw) and through the refinements of (iii) 500 and of F1 (F1's diffusion is (iii) 500's
file). The prediction S^0 (pred_xstart) of the steps in RECORD is kept as sketches too.

Scores (CPU): R_elem 4 px, eyes / nose 4 px, the eyes / nose strokes (data_scale.measure_job), R_out
(train_refine_stages.recall) and F4 (tools/measure_edge_prf.py, sigma 4, the TEED of opt120's references) ->
OUT/scores.csv; retention against the teacher V2 (data_scale's teacher.csv; R_out from train_refine_stages'
per_image). Sketches on this host's disk (LOCAL), rsynced to OUT/sketches by publish.

    gen | score | report | publish
OUT = outputs/swiftsketch_eval/guide_interval. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10.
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
OUT = trs.EV / "guide_interval"
LOCAL = Path(os.environ.get("GI_LOCAL", "/tmp/takei_guide_interval"))
CONFIGS = {"g2.5": 50, "g1.0": 0, "early25": 25, "early10": 10}  # the number of noisy steps without guidance
FINAL = ("raw", "iii500", "F1")
RECORD = (49, 45, 40, 30, 20, 10, 0)
NS = (16, 24, 32)
BATCH = 24
GUIDANCE = 2.5


def unguided(config, t, steps=50):
    """True if step t (49 = the noisiest) of config runs without guidance"""
    return t >= steps - CONFIGS[config]


def final_dir(config, method):
    return LOCAL / config / method


def record_dir(config, t):
    return LOCAL / config / f"pred_t{t}"


def gen():
    import torch

    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as su
    from ncond.generate_n import FEATURES_KEY, Sampler, load, write_sketch
    from utils.fixseed import fixseed
    from swiftsketch_final_eval import redraw

    spec = json.loads(trs.DIFFUSIONS["iii500"].read_text())
    f1 = json.loads(trs.EXTRA_SPEC["F1"].read_text())
    assert Path(f1["diffusion"]) == Path(spec["diffusion"])
    sampler = Sampler(spec["diffusion"], spec["refine"], GUIDANCE)
    refiners = {"iii500": sampler.refine, "F1": load(str(trs.EXTRA_REFINE["iii500"][1]))[1]}
    cfg, plain, diff = sampler.model, sampler.model.model, sampler.diffusion
    rows = trs.items("heldout")
    feats_all = [su.load_entry(str(trs.data_root("heldout") / c / f))[FEATURES_KEY] for c, f in rows]
    stems = [(c, Path(f).stem) for c, f in rows]
    for config in CONFIGS:
        for n in NS:
            finals = {mm: [final_dir(config, mm) / c / s / f"n{n}.svg" for c, s in stems] for mm in FINAL}
            recs = {t: [record_dir(config, t) / c / s / f"n{n}.svg" for c, s in stems] for t in RECORD}
            if all(p.with_name(f"n{n}_w5.png").exists() for ps in (*finals.values(), *recs.values()) for p in ps):
                continue
            fixseed(trs.SEED * 1000 + n)
            for k in range(0, len(rows), BATCH):
                feats = torch.stack(feats_all[k:k + BATCH])
                bs = feats.shape[0]
                with torch.no_grad():
                    img = torch.randn(bs, n, 4, 2)
                    for t in range(diff.num_timesteps - 1, -1, -1):
                        tt = torch.full((bs,), t, dtype=torch.long)
                        if unguided(config, t, diff.num_timesteps):
                            out = diff.p_sample(plain, img, tt, clip_denoised=False, image_features=feats, scale=None)
                        else:
                            out = diff.p_sample(cfg, img, tt, clip_denoised=False, image_features=feats,
                                                scale=torch.full((bs,), GUIDANCE))
                        if t in RECORD:
                            for p, path in zip(out["pred_xstart"], recs[t][k:k + BATCH]):
                                write_sketch(p, sampler.args, path)
                        img = out["sample"]
                    t0 = torch.zeros(bs, dtype=torch.long)
                    points = {"raw": img, **{mm: r(x=img, timesteps=t0, image_features=feats) for mm, r in refiners.items()}}
                for mm in FINAL:
                    for p, path in zip(points[mm], finals[mm][k:k + BATCH]):
                        write_sketch(p, sampler.args, path)
            for d in (*[final_dir(config, mm) for mm in FINAL], *[record_dir(config, t) for t in RECORD]):
                redraw(d, rows, f"n{n}")
            print(f"{config} n={n}", flush=True)
    return 0


def kinds():
    return [(config, mm) for config in CONFIGS for mm in FINAL] + \
           [(config, f"pred_t{t}") for config in CONFIGS for t in RECORD]


def measure_job(job):
    import swiftsketch_final_summary as summary  # noqa: F401

    name, c, s, n, png, svg = job
    row = ds.measure_job(job)
    row["R_out"], _ = trs.recall(ds.ts.reference("heldout"), c, s, Path(png))
    return row


def f4(config, kind, n):
    """tools/measure_edge_prf.py on one directory and n (as train_refine_stages.score) -> {sample: F4}"""
    d = LOCAL / config / kind
    sdir = d / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    tag = f"n{n}_w5"
    prf = sdir / f"{tag}_edge_prf.csv"
    if not prf.exists():
        with (sdir / f"{tag}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
            for c, f in trs.items("heldout"):
                s = Path(f).stem
                w.writerow([trs.refs_dir("heldout") / c / f"{s}.png", d / c / s / f"{tag}.png", c, n, s])
        subprocess.run([trs.PY, str(trs.REPO / "tools/measure_edge_prf.py"), "--inputs", str(sdir), "--conditions", tag,
                        "--teed", str(trs.refs_dir("heldout") / "teed"), "--output", str(prf)], check=True,
                       cwd=trs.REPO, stdout=subprocess.DEVNULL)
    return {r["sample_id"]: float(r["f_score"]) for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0}


def score(workers=8):
    os.chdir(trs.REPO)
    jobs = []
    for config, kind in kinds():
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                d = LOCAL / config / kind / c / s
                jobs.append(((config, kind), ("opt120", c, s, n, str(d / f"n{n}_w5.png"), str(d / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(measure_job, [j for _, j in jobs], chunksize=8))
    out = []
    f4s = {}
    for (key, job), r in zip(jobs, rows):
        n = job[3]
        if (key, n) not in f4s:
            f4s[(key, n)] = f4(*key, n) if not key[1].startswith("pred_t") else {}
        out.append({"config": key[0], "kind": key[1], **r, "F4": f4s[(key, n)].get(job[2], "")})
    ds.write_rows(OUT / "scores.csv", out)
    print(f"{len(out)} rows -> {OUT / 'scores.csv'}")
    return 0


# ---------------------------------------------------------------- report

def teacher_rows():
    t = {(r["set"], r["sample"], int(r["n"])): dict(r) for r in csv.DictReader((ds.OUT / "scores/teacher.csv").open())}
    for n in NS:
        for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
            if r["set"] == "heldout" and r["method"] == "teacher_V2":
                t[("opt120", r["sample"], n)]["R_out"] = r["R_out"]
    return t


def summary_of(sel, teacher):
    out = ds.summarize_rows(sel, teacher, {r["sample"] for r in sel})
    pairs = [(float(r["R_out"]), float(teacher[("opt120", r["sample"], int(r["n"]))]["R_out"])) for r in sel]
    out["R_out"] = float(np.mean([a for a, _ in pairs]) / np.mean([b for _, b in pairs]))
    f = [float(r["F4"]) for r in sel if r["F4"] != ""]
    out["F4"] = float(np.mean(f)) if f else float("nan")
    return out


def existing_check(rows):
    """g2.5 against train_refine_stages' heldout raw_iii500 / iii500 / F1 (CPU): mean |diff| of R_elem per image"""
    old = {}
    for n in NS:
        for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
            if r["set"] == "heldout":
                old[(r["method"], r["sample"], n)] = float(r["R_elem"])
    names = {"raw": "raw_iii500", "iii500": "iii500", "F1": "F1"}
    out = {}
    for kind, method in names.items():
        d = [abs(float(r["R_elem_4"]) - old[(method, r["sample"], int(r["n"]))]) for r in rows
             if r["config"] == "g2.5" and r["kind"] == kind and not np.isnan(float(r["R_elem_4"]))]
        out[kind] = (float(np.mean(d)), float(np.max(d)), sum(x < 1e-9 for x in d), len(d))
    return out


def report():
    rows = list(csv.DictReader((OUT / "scores.csv").open(newline="")))
    teacher = teacher_rows()
    table = []
    for config, kind in kinds():
        for n in (*NS, "all"):
            sel = [r for r in rows if r["config"] == config and r["kind"] == kind and (n == "all" or int(r["n"]) == n)]
            table.append({"config": config, "kind": kind, "n": n, **summary_of(sel, teacher)})
    ds.write_rows(OUT / "table.csv", table)
    chk = existing_check(rows)
    labels = {"g2.5": "全区間 2.5", "g1.0": "全区間 1.0", "early25": "前半 25 は 1.0", "early10": "前半 10 は 1.0"}
    kinds_label = {"raw": "精製の前", "iii500": "(iii) 500 の精製", "F1": "F1 の精製"}
    md = ["# guidance をかける区間と、生成の途中で目が減る時", "",
          "tools/guide_interval.py。(iii) 500 の拡散、opt120、n = 16・24・32（表はまとめた値、n ごとは table.csv）、乱数 0、"
          "CPU。「前半」はノイズの大きい側（t = 49 から）。保持率は教師 V2 に対する値（同じ画像・n）、F4 は平均。", "",
          "全区間 2.5 と既存の train_refine_stages（CPU）の R_elem の一致（画像ごとの差の平均・最大、一致した数 / 数）：" +
          "、".join(f"{kinds_label[k]} {v[0]:.1e}・{v[1]:.1e}（{v[2]} / {v[3]}）" for k, v in chk.items()), ""]
    for kind in FINAL:
        md += [f"## 1. {kinds_label[kind]}", "",
               "| 設定 | 目の本数比 | 目 ≥ 1 | eyes | nose | R_elem | R_out | F4 |", "|---|---|---|---|---|---|---|---|"]
        for e in table:
            if e["kind"] == kind and e["n"] == "all":
                md.append(f"| {labels[e['config']]} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                          f"{e['nose']:.2f} | {e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
        md.append("")
    md += ["## 2. 生成の途中の Ŝ⁰（精製なし）", "", "教師の目 ≥ 1 は 0.69 前後。", ""]
    for config in CONFIGS:
        md += [f"### {labels[config]}", "", "| t | 目の本数比 | 目 ≥ 1 | R_elem | R_out |", "|---|---|---|---|---|"]
        for t in RECORD:
            e = [x for x in table if x["config"] == config and x["kind"] == f"pred_t{t}" and x["n"] == "all"][0]
            md.append(f"| {t} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['R_elem_4']:.2f} | {e['R_out']:.2f} |")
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
    OUT.mkdir(parents=True, exist_ok=True)
    sys.exit({"gen": gen, "score": score, "report": report, "publish": publish}[sys.argv[1]]())
