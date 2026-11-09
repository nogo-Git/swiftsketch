"""Where the element recall of (iii) and (ii) is lost: the diffusion output, the public refinement
network, the refinement network trained again per condition; on the CPU (no GPU).

The 120 images of the comparison with the optimization (outputs/swiftsketch_eval/final/lists/
opt120.txt), seed 0, n = 16 / 24 / 32, for cond_iii and cond_ii (their final.json diffusion
model). One diffusion sample per image and n (as ncond.generate_n: guidance 2.5, 50 steps, the
generator seeded with seed * 1000 + n, the images in list order in batches of 24), and from it
three sketches:

    raw      the diffusion output as it is
    public   the public refinement network (SwiftSketch/save/refinement-network/model000430000.pt)
             at t = 0 on the n strokes
    own      the condition's refinement network (final.json "refine"), as the final evaluation

On the CPU the random draws differ from the final evaluation's (GPU), so "own" is generated
again here; the evaluation's sketches are in the table for reference. The diffusion's training
loss LPIPS (loaded on the GPU when the diffusion is built, never used for sampling) is replaced
by a stub in this process.

    gen      (mysketch_env) OUT/gen/<cond>/<variant>/<class>/<sample>/n<n>_s0.svg, .png, _w5.png
             (stroke-width 5.0 at 512, as the evaluation)
    score    (mysketch_env_qwen) per (cond, variant, n), w5: F4 (tools/measure_edge_prf.py,
             sigma 4), Recognition (the CLIP scorer on the CPU, tools/swiftsketch_recognition_full.py),
             DreamSim / MS-SSIM (~/sketch/eval/compute_xdog_perceptual_scores.py --device cpu),
             R_out / R_elem (tools/swiftsketch_final_summary.py) -> OUT/per_image.csv
    report   OUT/report.md, table.csv, tests.csv: the teachers (V2, ControlSketch: the final
             evaluation's scores of the 120), each stage, the evaluation's own-refined sketches;
             per image own - raw and public - raw, (iii) - (ii) per stage: mean, SE, Wilcoxon p

OUT = outputs/swiftsketch_eval/refine_stages.
Usage: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python tools/swiftsketch_refine_stages.py gen | score | report
"""

import csv
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SS = REPO / "SwiftSketch"
EVAL = REPO / "outputs/swiftsketch_eval"
FINAL = EVAL / "final"
OUT = EVAL / "refine_stages"
DATA = REPO / "outputs/swiftsketch_data/heldout"
REFS = EVAL / "refs/heldout"
LIST = FINAL / "lists/opt120.txt"
PUBLIC_REFINE = SS / "save/refinement-network/model000430000.pt"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
CONDS = ("cond_iii", "cond_ii")
VARIANTS = ("raw", "public", "own")
NS = (16, 24, 32)
SEED = 0
BATCH = 24
METRICS = ("F4", "Recognition", "DreamSim", "MS-SSIM", "R_out", "R_elem")
NAMES = {"cond_iii": "(iii)", "cond_ii": "(ii)", "raw": "精製なし", "public": "公開の精製", "own": "学習し直した精製",
         "eval": "学習し直した精製（評価の本番、GPU）", "V2": "V2（(iii) の教師）", "CS": "ControlSketch（(ii) の教師）"}


def rows():
    return [line.split() for line in LIST.read_text().splitlines() if line.strip()]


def gen():
    import torch

    sys.path.insert(0, str(SS))
    os.chdir(SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:  # a training loss only; sampling never calls it
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, Sampler, load, write_sketch
    from utils.fixseed import fixseed
    from swiftsketch_final_eval import redraw

    items = rows()
    features = [sketch_utils.load_entry(str(DATA / c / f))[FEATURES_KEY] for c, f in items]
    public = load(str(PUBLIC_REFINE))[1]
    for cond in CONDS:
        spec = json.loads((REPO / "outputs/swiftsketch_runs" / cond / "final.json").read_text())
        assert spec["cut_from"] == 0
        sampler = Sampler(spec["diffusion"], spec["refine"], 2.5)
        refiners = {"public": public, "own": sampler.refine}
        for n in NS:
            targets = {v: [OUT / "gen" / cond / v / c / Path(f).stem / f"n{n}_s{SEED}.svg" for c, f in items] for v in VARIANTS}
            if all(t.with_name(f"n{n}_s{SEED}_w5.png").exists() for ts in targets.values() for t in ts):
                continue
            fixseed(SEED * 1000 + n)
            for k in range(0, len(items), BATCH):
                feats = torch.stack(features[k:k + BATCH])
                with torch.no_grad():
                    raw = sampler(feats, n, refine=False)
                    t0 = torch.zeros(feats.shape[0], dtype=torch.long)
                    points = {"raw": raw, **{v: r(x=raw, timesteps=t0, image_features=feats) for v, r in refiners.items()}}
                for v in VARIANTS:
                    for p, t in zip(points[v].cpu(), targets[v][k:k + BATCH]):
                        write_sketch(p, sampler.args, t)
            for v in VARIANTS:
                redraw(OUT / "gen" / cond / v, items, f"n{n}_s{SEED}")
            print(f"{cond} n={n}: {len(items)} x {len(VARIANTS)}", flush=True)
    return 0


def score():
    sys.path.insert(0, str(REPO / "tools"))
    import swiftsketch_final_summary as summary
    import swiftsketch_recognition_full as rf

    items = rows()
    scorer = rf.scorer()
    reference = summary.HeldoutReference()
    out_rows = []
    for cond in CONDS:
        for v in VARIANTS:
            gen_dir = OUT / "gen" / cond / v
            sdir = gen_dir / "scores"
            sdir.mkdir(parents=True, exist_ok=True)
            for n in NS:
                tag = f"n{n}_s{SEED}_w5"
                inputs = sdir / f"{tag}.csv"
                with inputs.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
                    for c, name in items:
                        s = Path(name).stem
                        w.writerow([REFS / c / f"{s}.png", gen_dir / c / s / f"{tag}.png", c, n, s])
                prf = sdir / f"{tag}_edge_prf.csv"
                if not prf.exists():
                    subprocess.run([PY, str(REPO / "tools/measure_edge_prf.py"), "--inputs", str(sdir), "--conditions", tag,
                                    "--teed", str(REFS / "teed"), "--output", str(prf)], check=True, cwd=REPO)
                per = sdir / f"{tag}_perceptual.json"
                if not per.exists():
                    subprocess.run([QPY, str(Path.home() / "sketch/eval/compute_xdog_perceptual_scores.py"), "--input-csv",
                                    str(inputs), "--output", str(per), "--device", "cpu"], check=True,
                                   cwd=Path.home() / "sketch/eval", env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                f4 = {r["sample_id"]: float(r["f_score"]) for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0}
                perceptual = {r["sample_id"]: r for r in json.loads(per.read_text())["results"]}
                for c, name in items:
                    s = Path(name).stem
                    png = gen_dir / c / s / f"{tag}.png"
                    if perceptual[s]["xdog_image"] != str(png):
                        raise SystemExit(f"{png}: perceptual JSON is for another sketch")
                    prob = rf.probabilities(scorer, str(png))
                    item = {"class": c, "sample": s, "sketch": str(png)}
                    summary.part_recall(item, reference)
                    out_rows.append({"cond": cond, "variant": v, "n": n, "class": c, "sample": s, "F4": f4[s],
                                     "Recognition": float(prob[rf.class_index(scorer, c)]),
                                     "DreamSim": perceptual[s]["dreamsim_distance"], "MS-SSIM": perceptual[s]["ms_ssim"],
                                     "R_out": item["R_out"], "R_elem": item["R_elem"]})
                print(f"{cond} {v} n={n}: " + " ".join(f"{m} {st.mean(r[m] for r in out_rows[-len(items):]):.3f}"
                                                      for m in METRICS), flush=True)
    with (OUT / "per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    return 0


def report():
    from scipy.stats import wilcoxon

    vals = {}
    for r in csv.DictReader((OUT / "per_image.csv").open()):
        for m in METRICS:
            vals[(r["cond"], r["variant"], int(r["n"]), m, r["sample"])] = float(r[m])
    samples = [Path(f).stem for _, f in rows()]
    for r in csv.DictReader((FINAL / "summary/per_image.csv").open()):
        if r["width"] != "w5" or r["seed"] != "0" or r["sample"] not in samples:
            continue
        key = {"cond_iii": ("cond_iii", "eval"), "cond_ii": ("cond_ii", "eval"), "V2": ("V2", "-"), "CS": ("CS", "-")}.get(r["method"])
        if key and (r["method"] in ("V2", "CS") or r["set"] == "heldout"):
            for m in METRICS:
                vals[(*key, int(r["n"]), m, r["sample"])] = float(r[m])

    def arr(cond, v, n, m):
        return np.array([vals[(cond, v, n, m, s)] for s in samples])

    table, tests = [], []
    md = ["# 精製ネットワークの段階ごとの値（最適化との比較の 120 枚、乱数 0、太さ 5.0）", "",
          "精製なし・公開の精製・学習し直した精製は、CPU で引いた同じ拡散モデルの出力から作った 3 通り。"
          "「評価の本番」は 11/8〜9 の GPU での生成（乱数の引き方が違うので別のスケッチ）。DreamSim は距離（低いほどよい）。", ""]
    for n in NS:
        md += [f"## n = {n}", "", "| 手法 | 段階 | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        order = [("V2", "-")] + [("cond_iii", v) for v in (*VARIANTS, "eval")] + [("CS", "-")] + [("cond_ii", v) for v in (*VARIANTS, "eval")]
        for cond, v in order:
            row = {"n": n, "method": NAMES[cond], "stage": "教師" if v == "-" else NAMES[v], **{m: arr(cond, v, n, m).mean() for m in METRICS}}
            table.append(row)
            md.append(f"| {row['method']} | {row['stage']} | " + " | ".join(f"{row[m]:.3f}" for m in METRICS) + " |")
        md += ["", "差（1 枚ごとの差の平均 ± SE、Wilcoxon p）", "", "| 差 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        pairs = [(f"{NAMES[c]} 学習し直した精製 − 精製なし", (c, "own"), (c, "raw")) for c in CONDS]
        pairs += [(f"{NAMES[c]} 公開の精製 − 精製なし", (c, "public"), (c, "raw")) for c in CONDS]
        pairs += [(f"(iii) − (ii)：{NAMES[v]}", ("cond_iii", v), ("cond_ii", v)) for v in VARIANTS]
        pairs += [("教師 V2 − ControlSketch", ("V2", "-"), ("CS", "-"))]
        for label, a, b in pairs:
            cells = []
            for m in METRICS:
                d = arr(*a, n, m) - arr(*b, n, m)
                p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
                se = d.std(ddof=1) / len(d) ** 0.5
                tests.append({"n": n, "pair": label, "metric": m, "diff": d.mean(), "se": se, "p": p})
                cells.append(f"{d.mean():+.3f} ± {se:.3f} ({p:.1g})")
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    for name, rs in (("table.csv", table), ("tests.csv", tests)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    cmds = sys.argv[1:]
    if not cmds or not set(cmds) <= {"gen", "score", "report"}:
        raise SystemExit(__doc__)
    sys.path.insert(0, str(REPO / "tools"))
    for cmd in cmds:
        {"gen": gen, "score": score, "report": report}[cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
