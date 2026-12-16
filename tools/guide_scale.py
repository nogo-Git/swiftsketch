"""The strength of the classifier-free guidance of the production models, no training (the user's request of 12/16:
(a) from scratch kept much more of the elements at guidance 1.0 than at 2.5; do the production models too?).

As tools/train_refine_stages.py (the same 120 training images and opt120, seed 0, n = 16, 24, 32, the generator
seeded with seed * 1000 + n, the images in list order in batches of 24, the students raw_iii500 / iii500 / F1 /
raw_ii500 / ii500 / F1cs, the same scores and teachers), with the guidance of ncond.generate_n.Sampler set to each
of GUIDES (2.5 is the value used so far; 1.0 is the conditional output: the CFG wrapper with scale 1,
uncond + 1 * (cond - uncond)) and the generation on the
GPU (train_refine_stages generated on the CPU: its 2.5 is shown beside ours as a check, not as the 2.5 point).

Outputs are written on this host's disk (LOCAL/g<g>, the user's request of 12/16: /home is slow), with lists,
selection.json and refs linked to train_refine_stages; publish rsyncs them without the links to OUT.

    gen G N...        the students for guidance G (mysketch_env, the GPU)
    score G N...      (mysketch_env_qwen, CPU) -> LOCAL/g<G>/per_image_n<N>.csv
    report            LOCAL/report.md: retention (mean student / mean teacher of train_refine_stages' per_image,
                      teacher V2 for (iii) 500 and F1, ControlSketch for (ii) 500 and F1cs) of R_elem, R_out,
                      Recognition and the mean F4, per set, model, n and guidance
    publish           rsync -a --no-links LOCAL/ OUT/
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

GUIDES = (1.0, 1.5, 2.0, 2.5, 3.0)
NS = (16, 24, 32)
HOME_TRS = trs.OUT
OUT = trs.EV / "guide_scale"
LOCAL = Path(os.environ.get("GS_LOCAL", "/tmp/takei_guide_scale"))
LINKS = ("lists", "selection.json", "refs")
METRICS = ("R_elem", "R_out", "Recognition", "F4")
RETAINED = ("R_elem", "R_out", "Recognition")


def gdir(g):
    return LOCAL / f"g{float(g)}"


def use(g):
    """trs writes under LOCAL/g<g>; its lists, selection and the training refs are train_refine_stages'"""
    out = gdir(g)
    out.mkdir(parents=True, exist_ok=True)
    for name in LINKS:
        link = out / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(HOME_TRS / name)
    trs.OUT = out
    return out


def gen(g, ns):
    import torch

    use(g)
    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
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

    dev = dist_util.dev()
    for diff, spec_path in trs.DIFFUSIONS.items():
        spec = json.loads(spec_path.read_text())
        assert spec["cut_from"] == 0
        sampler = Sampler(spec["diffusion"], spec["refine"], 2.5)  # with the CFG wrapper ...
        # ... and the scale g below (as Sampler.__call__, which passes no scale at 1.0 and then fails)
        extra_name, extra_path = trs.EXTRA_REFINE[diff]
        refiners = {diff: sampler.refine, extra_name: load(str(extra_path))[1].to(dev).eval()}
        sampler.refine.to(dev).eval()
        methods = (f"raw_{diff}", *refiners)
        for n in ns:
            for image_set in trs.SETS:
                rows = trs.items(image_set)
                targets = {m: [trs.gen_dir(image_set, m) / c / Path(f).stem / f"n{n}_s{trs.SEED}.svg"
                               for c, f in rows] for m in methods}
                if all(t.with_name(f"n{n}_s{trs.SEED}_w5.png").exists() for ts in targets.values() for t in ts):
                    continue
                features = [sketch_utils.load_entry(str(trs.data_root(image_set) / c / f))[FEATURES_KEY]
                            for c, f in rows]
                fixseed(trs.SEED * 1000 + n)
                for k in range(0, len(rows), trs.BATCH):
                    feats = torch.stack(features[k:k + trs.BATCH]).to(dev)
                    with torch.no_grad():
                        scale = torch.full((feats.shape[0],), float(g), device=dev)  # Sampler drops 1.0
                        raw = sampler.diffusion.p_sample_loop(
                            sampler.model, (feats.shape[0], n, 4, 2), noise=None, clip_denoised=False,
                            image_features=feats, scale=scale, progress=False)
                        t0 = torch.zeros(feats.shape[0], dtype=torch.long, device=dev)
                        points = {f"raw_{diff}": raw,
                                  **{m: r(x=raw, timesteps=t0, image_features=feats) for m, r in refiners.items()}}
                    for m in methods:
                        for p, t in zip(points[m].cpu(), targets[m][k:k + trs.BATCH]):
                            write_sketch(p, sampler.args, t)
                for m in methods:
                    redraw(trs.gen_dir(image_set, m), rows, f"n{n}_s{trs.SEED}")
                print(f"g {g} {diff} {image_set} n={n}: {len(rows)} x {len(methods)}", flush=True)
    return 0


def score(g, ns):
    """trs.score of the students only (the teachers' rows are train_refine_stages')"""
    use(g)
    trs.METHODS = trs.STUDENTS
    for n in ns:
        if not (gdir(g) / f"per_image_n{n}.csv").exists():
            trs.score(n)
    return 0


def means(path):
    """{(set, method, metric): (sum, count) per sample} of a per_image csv"""
    out = {}
    for r in csv.DictReader(Path(path).open(newline="")):
        for m in METRICS:
            out.setdefault((r["set"], r["method"], m), {})[r["sample"]] = float(r[m])
    return out


def retention(student, teacher):
    s = np.array([student[k] for k in sorted(student)])
    t = np.array([teacher[k] for k in sorted(student)])
    return trs.retention(s, t)


def table(home, rows_g):
    """[(set, method, n, metric, {g: value})]: retention for RETAINED, the mean for F4"""
    out = []
    for image_set in trs.SETS:
        for method in trs.STUDENTS:
            for n in sorted(home):
                teacher = home[n]
                for m in METRICS:
                    vals = {}
                    for g, per in rows_g.items():
                        if n not in per or (image_set, method, m) not in per[n]:
                            continue
                        st = per[n][(image_set, method, m)]
                        if m == "F4":
                            vals[g] = float(np.nanmean(list(st.values())))
                        else:
                            vals[g] = retention(st, teacher[(image_set, trs.TEACHER_OF[method], m)])
                    out.append((image_set, method, n, m, vals))
    return out


def report():
    home = {n: means(HOME_TRS / f"per_image_n{n}.csv") for n in NS}
    rows_g = {g: {n: means(gdir(g) / f"per_image_n{n}.csv") for n in NS
                  if (gdir(g) / f"per_image_n{n}.csv").exists()} for g in GUIDES}
    rows_g["CPU 2.5"] = home
    cols = [*GUIDES, "CPU 2.5"]
    t = table(home, rows_g)
    md = ["# ガイダンスの強さと構成要素の保持（本番のモデル、学習なし）", "",
          "tools/guide_scale.py。train_refine_stages と同じ画像・乱数 0・n・精製で、生成の guidance だけを変えた"
          "（1.0 は条件付きのモデルだけ）。生成は GPU。CPU 2.5 は train_refine_stages の CPU での生成（確かめ用）。"
          "R_elem・R_out・Recognition は教師（(iii) 500・F1 は V2、(ii) 500・F1cs は ControlSketch）に対する保持率、"
          "F4 は平均。", ""]
    for m in METRICS:
        md += [f"## {m}{'（保持率）' if m in RETAINED else '（平均）'}", "",
               "| 画像 | モデル | n | " + " | ".join(str(c) for c in cols) + " |",
               "|---|---|---|" + "---|" * len(cols)]
        for image_set, method, n, mm, vals in t:
            if mm != m:
                continue
            md.append(f"| {trs.NAMES[image_set]} | {trs.NAMES[method]} | {n} | " +
                      " | ".join(f"{vals[c]:.3f}" if c in vals else "" for c in cols) + " |")
        md.append("")
    with (LOCAL / "table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "method", "n", "metric", *cols])
        for image_set, method, n, m, vals in t:
            w.writerow([image_set, method, n, m, *[vals.get(c, "") for c in cols]])
    (LOCAL / "report.md").write_text("\n".join(md) + "\n")
    print(LOCAL / "report.md")
    return 0


def publish():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--no-links", f"{LOCAL}/", f"{OUT}/"], check=True)
    return 0


def main(argv):
    cmd, *args = argv
    if cmd in ("gen", "score"):
        g = float(args[0])
        assert g in GUIDES, g
        ns = [int(a) for a in args[1:]] or list(NS)
        return (gen if cmd == "gen" else score)(g, ns)
    return {"report": report, "publish": publish}[cmd]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
