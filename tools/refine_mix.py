"""Ways of applying F1's refinement to (iii) 500's strokes (CPU, no training; the user's request of 12/17).

Inputs (opt120, n = 16, 24, 32; the existing sketches, read back from their SVGs):
    gen           (iii) 500's generation, guidance 2.5 at every step, before refinement
                  (train_refine_stages gen/heldout/raw_iii500, n{n}_s0.svg)
    near_teacher  (iii) 500's one-step S^0 from the teacher V2 strokes at t = 0, no guidance
                  (denoise_probe sketches/iii500/gnone/t0)
Ways (the refinement is F1's refine network, outputs/auto_improve/runs/it06_P_E3_10k, run once per input):
    none          the input as it is
    F1            the refined strokes (for gen: checked against train_refine_stages' F1)
    mix0.25/0.5/0.75   (1 - a) * input + a * refined, per control point
    outline_pre   refined only for the strokes on the outline (most of the 64 points within 4 px of the outline
                  contour of the SAM 3 masks, tolerance_strokes.outline_strokes) judged on the input strokes;
                  the others as input. Uses the evaluation's masks: an upper bound that has seen the answer
    outline_post  the same, judged on the refined strokes

Scores: guide_interval.measure_job (R_elem 4 px, eyes / nose 4 px, eyes / nose strokes, R_out), F4
(measure_edge_prf.py, sigma 4) and Recognition (swiftsketch_recognition_full, the CLIP scorer). Retention against
the teacher V2 as guide_interval.

    make | score | report | publish
OUT = outputs/swiftsketch_eval/refine_mix. CPU only (CUDA_VISIBLE_DEVICES=).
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
import guide_interval as gi  # noqa: E402

ds, trs = gi.ds, gi.trs
OUT = trs.EV / "refine_mix"
LOCAL = Path(os.environ.get("RM_LOCAL", "/tmp/takei_refine_mix"))
SOURCES = ("gen", "near_teacher")
WAYS = ("none", "F1", "mix0.25", "mix0.5", "mix0.75", "outline_pre", "outline_post")
NS = (16, 24, 32)
BATCH = 24
TOL = 4.0


def source_svg(source, c, s, n):
    if source == "gen":
        return trs.gen_dir("heldout", "raw_iii500") / c / s / f"n{n}_s{trs.SEED}.svg"
    return trs.EV / "denoise_probe/sketches/iii500/gnone/t0/opt120" / c / s / f"n{n}.svg"


def out_dir(source, way):
    return LOCAL / source / way


def mix(a, b, alpha):
    """(1 - alpha) * a + alpha * b"""
    return (1 - alpha) * a + alpha * b


def pick(a, b, mask):
    """b for the strokes where mask (n,) is True, else a; a, b (n, 4, 2)"""
    m = np.asarray(mask, dtype=bool).reshape(-1, *([1] * (np.ndim(a) - 1)))
    return np.where(m, b, a)


def on_outline(svg_text, outline_dist, shape, tol=TOL):
    """[bool] per stroke: most of its 64 points within tol px of the outline contour (512 canvas)"""
    import teacher_stroke_spread as tss
    import tolerance_strokes as ts

    h, w = shape
    out = []
    for segs in tss.parse_paths(ts.svg_512(svg_text)):
        pts = tss.sample_path(segs)
        xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
        out.append(bool((outline_dist[yi, xi] <= tol).mean() > 0.5))
    return out


def make():
    import torch
    from scipy.ndimage import distance_transform_edt

    import tolerance_strokes as ts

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
    from utils.get_data import normalize_control_points

    spec = json.loads(trs.DIFFUSIONS["iii500"].read_text())
    args = Sampler(spec["diffusion"], spec["refine"], 2.5).args
    refiner = load(str(trs.EXTRA_REFINE["iii500"][1]))[1]
    rows = trs.items("heldout")
    stems = [(c, Path(f).stem) for c, f in rows]
    feats_all = [su.load_entry(str(trs.data_root("heldout") / c / f))[FEATURES_KEY] for c, f in rows]
    masks = ts.SetMasks("heldout")
    odist = {}
    for c, s in stems:
        ref = masks(c, s)
        odist[(c, s)] = (distance_transform_edt(~ref["outline"]), ref["shape"])
    meta = {}
    for source in SOURCES:
        for n in NS:
            if all((out_dir(source, w) / c / s / f"n{n}_w5.png").exists() for w in WAYS for c, s in stems):
                continue
            pts = []
            for c, s in stems:
                cp, size = su.extract_control_points_from_svg(source_svg(source, c, s, n).read_text())
                pts.append(normalize_control_points(cp * (args.canvas_width / size), args.canvas_width,
                                                    args.scaling_factor).float())
            x = torch.stack(pts)
            refined = []
            with torch.no_grad():
                for k in range(0, len(rows), BATCH):
                    xb = x[k:k + BATCH]
                    refined.append(refiner(x=xb, timesteps=torch.zeros(xb.shape[0], dtype=torch.long),
                                           image_features=torch.stack(feats_all[k:k + BATCH])))
            y = torch.cat(refined)
            ways = {"none": x, "F1": y, **{f"mix{a}": mix(x, y, a) for a in (0.25, 0.5, 0.75)}}
            for w in ("none", "F1"):
                for i, (c, s) in enumerate(stems):
                    write_sketch(ways[w][i], args, out_dir(source, w) / c / s / f"n{n}.svg")
            for which, base in (("outline_pre", "none"), ("outline_post", "F1")):
                sel = []
                for i, (c, s) in enumerate(stems):
                    d, shape = odist[(c, s)]
                    mask = on_outline((out_dir(source, base) / c / s / f"n{n}.svg").read_text(), d, shape)
                    sel.append(torch.from_numpy(pick(x[i].numpy(), y[i].numpy(), mask)))
                    meta[f"{source}/{which}/n{n}/{c}/{s}"] = sum(mask)
                ways[which] = torch.stack(sel)
            for w in WAYS[2:]:
                for i, (c, s) in enumerate(stems):
                    write_sketch(ways[w][i], args, out_dir(source, w) / c / s / f"n{n}.svg")
            for w in WAYS:
                redraw(out_dir(source, w), rows, f"n{n}")
            print(f"{source} n={n}", flush=True)
    if meta:
        (LOCAL / "outline_strokes.json").write_text(json.dumps(meta))
    return 0


def kinds():
    return [(source, w) for source in SOURCES for w in WAYS]


def f4(source, way, n):
    d = out_dir(source, way)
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
    import swiftsketch_recognition_full as rf

    os.chdir(trs.REPO)
    jobs = []
    for key in kinds():
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                d = out_dir(*key) / c / s
                jobs.append((key, ("opt120", c, s, n, str(d / f"n{n}_w5.png"), str(d / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(gi.measure_job, [j for _, j in jobs], chunksize=8))
    scorer = rf.scorer()
    f4s = {}
    out = []
    for (key, job), r in zip(jobs, rows):
        n = job[3]
        if (key, n) not in f4s:
            f4s[(key, n)] = f4(*key, n)
        prob = rf.probabilities(scorer, job[4])
        out.append({"source": key[0], "way": key[1], **r, "F4": f4s[(key, n)][job[2]],
                    "Recognition": float(prob[rf.class_index(scorer, job[1])])})
    ds.write_rows(OUT / "scores.csv", out)
    print(f"{len(out)} rows -> {OUT / 'scores.csv'}")
    return 0


# ---------------------------------------------------------------- report

def existing_check(rows):
    """gen / none and gen / F1 against train_refine_stages' raw_iii500 and F1: |diff| of R_elem per image"""
    old = {}
    for n in NS:
        for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
            if r["set"] == "heldout":
                old[(r["method"], r["sample"], n)] = float(r["R_elem"])
    out = {}
    for way, method in (("none", "raw_iii500"), ("F1", "F1")):
        d = [abs(float(r["R_elem_4"]) - old[(method, r["sample"], int(r["n"]))]) for r in rows
             if r["source"] == "gen" and r["way"] == way and not np.isnan(float(r["R_elem_4"]))]
        out[way] = (float(np.mean(d)), float(np.max(d)), sum(x < 1e-6 for x in d), len(d))
    return out


def outline_share():
    p = OUT / "outline_strokes.json"
    if not p.exists():
        return {}
    meta = json.loads(p.read_text())
    out = {}
    for key, k in meta.items():
        source, which, n = key.split("/")[:3]
        out.setdefault((source, which), []).append(k / int(n[1:]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def report():
    rows = list(csv.DictReader((OUT / "scores.csv").open(newline="")))
    teacher = gi.teacher_rows()
    table = []
    for source, way in kinds():
        for n in (*NS, "all"):
            sel = [r for r in rows if r["source"] == source and r["way"] == way and (n == "all" or int(r["n"]) == n)]
            e = gi.summary_of(sel, teacher)
            e["Recognition"] = float(np.mean([float(r["Recognition"]) for r in sel]))
            table.append({"source": source, "way": way, "n": n, **e})
    ds.write_rows(OUT / "table.csv", table)
    chk = existing_check(rows)
    share = outline_share()
    labels = {"none": "精製なし", "F1": "F1 の精製", "mix0.25": "混ぜる α = 0.25", "mix0.5": "混ぜる α = 0.5",
              "mix0.75": "混ぜる α = 0.75", "outline_pre": "外形の線だけ（前で判定）",
              "outline_post": "外形の線だけ（後で判定）"}
    titles = {"gen": "(iii) 500 の生成（全区間 2.5）", "near_teacher": "参考：ほぼ教師の入力（1 回の復元の t = 0、ガイダンスなし）"}
    md = ["# F1 の精製のかけ方", "",
          "tools/refine_mix.py。opt120、n = 16・24・32 をまとめた値（n ごとは table.csv）、CPU。保持率は教師 V2 に対する値"
          "（同じ画像・n）、F4・Recognition は平均。α は精製の後の割合。「外形の線だけ」は、点の過半が外形の輪郭（評価用の "
          "SAM 3 のマスク）から 4 px 以内の線だけを精製の後にしたもので、答えを見た上限。", "",
          "既存の train_refine_stages との R_elem の一致（画像ごとの差の平均・最大、一致した数 / 数）：" +
          "、".join(f"{labels[k]} {v[0]:.1e}・{v[1]:.1e}（{v[2]} / {v[3]}）" for k, v in chk.items()), "",
          "外形と判定した線の割合：" + "、".join(f"{titles[s].split('（')[0]} {labels[w]} {v:.2f}"
                                       for (s, w), v in sorted(share.items())), ""]
    for source in SOURCES:
        md += [f"## {titles[source]}", "",
               "| かけ方 | 目の本数比 | 目 ≥ 1 | eyes | nose | R_elem | R_out | F4 | Recog. |",
               "|---|---|---|---|---|---|---|---|---|"]
        for e in table:
            if e["source"] == source and e["n"] == "all":
                md.append(f"| {labels[e['way']]} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                          f"{e['nose']:.2f} | {e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} | "
                          f"{e['Recognition']:.3f} |")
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
    LOCAL.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "make":
        r = make()
        if (LOCAL / "outline_strokes.json").exists():
            (OUT / "outline_strokes.json").write_text((LOCAL / "outline_strokes.json").read_text())
        sys.exit(r)
    sys.exit({"score": score, "report": report, "publish": publish}[cmd]())
