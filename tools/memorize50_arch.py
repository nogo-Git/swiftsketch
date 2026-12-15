"""Does the output form decide whether the diffusion can carry the input strokes over at small noise? (the user's
request of 12/15, design approved 12/15). Two models trained from scratch on the 50 images of memorize50:

  a_direct  S^0 = F(x_t, t, image)                        ncond.train_n (the present form)
  b_edm     S^0 = c_skip(t) x_t + c_out(t) F(x_t, t, image)  SwiftSketchEDM of iter02 (SwiftSketch/autoimp/
            model_skip.py, sigma_d 0.92; the 50 images: 0.926), trained by `train` here: ncond.train_n with the
            EDM model built from the schedule alone (model_skip.create_model builds the diffusion and its LPIPS
            VGG first, which uses the random numbers, so a and b would not start from the same weights)

The same F (the public args.json: trans_dec, 8 layers, 512), random initialization with the same seed (no public or
(iii) 500 weights), the same 50 images and V2 teacher (the training cache of memorize50 iii500), batch 32 (micro 16),
lr 5e-5 (that of the public training from scratch), L1_points + 0.2 LPIPS, cond_mask_prob 0.1. At most 40,000
steps; saved every 1,000 (all kept); measured at 1K 2K 5K 10K 20K 30K 40K as memorize50 (gen guidance 2.5; 1.0 at
20K 30K 40K; one step from the teacher noised to t = 1 5 11) and the loss by t (as memorize50_lr.tloss).

watch (CPU, where the session is; every 5 min) writes runs/<cond>/STOP and OUT/stopped_<cond>.txt when
  diverged    a loss is not finite, or 3 rows in a row (after step 2,000) above 1.5 x the lowest row so far
  outline     the gen R_out retention at a save point is 0.20 below the best save point so far (mean of n) or
              0.25 below it at one n
  converged   at 20K or 30K: the training loss (mean of the 500 steps before the save point) improved < 2 %
              over the previous save point, and the t = 1 one-step stroke distance changed < 0.2 px

Judgement (the user's): mainly gen (guidance 2.5, no refinement): b better than a in R_elem retention at the same
save point with the outline retention not lower -> the output form matters. One-step and loss by t: where the
difference appears. The outline retention of a and b side by side (iter02's S2 lost 0.097 of outline).

    launch COND... | queue COND... | drive COND --gpu UUID | evalstep COND STEP | tloss COND STEP | watch | score | free | check
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memorize50 as m  # noqa: E402
import memorize50_lr as ml  # noqa: E402  (its import points m.OUT at its own run; set again below)

OUT = Path(os.environ.get("MEM_ARCH_OUT", m.trs.EV / "memorize50_arch"))
os.environ["MEM_OUT"] = str(OUT)
m.alphas_cumprod()  # cached from the (iii) 500 args.json before CONDS changes; checked against ours in check()
OLD = m.trs.EV / "memorize50"
V2 = {"root": m.CONDS["iii500"]["root"], "teacher": m.CONDS["iii500"]["teacher"]}
CONDS = {"a_direct": {**V2, "edm": False}, "b_edm": {**V2, "edm": True}}
m.OUT = OUT
m.CONDS = CONDS
m.STEPS = (1000, 2000, 5000, 10000, 20000, 30000, 40000)
m.G1_STEPS = (20000, 30000, 40000)
m.TOTAL = 40000
LR = "5e-5"
FLAGS = list(m.TRAIN_FLAGS)
FLAGS[FLAGS.index("--lr") + 1] = LR
SCRIPT = Path(__file__).resolve()
CONVERGE_AT = (20000, 30000)
LOSS_GAIN, T1_CHANGE = 0.02, 0.2
DIVERGE_RATIO, DIVERGE_ROWS, DIVERGE_AFTER = 1.5, 3, 2000
OUT_DROP_MEAN, OUT_DROP_ONE = 0.20, 0.25
SCALE_PX = 512 / 4  # normalized [-2, 2] -> 512 px (as memorize50.score)
log = m.log


def model_path(cond, step):
    return OUT / "runs" / cond / f"model{step:09d}.pt"


m.model_path = model_path


def stop_file(cond):
    return OUT / "runs" / cond / "STOP"


def tloss_path(cond, step):
    return OUT / "tloss" / f"{cond}_s{step}.json"


def failed(cond, kind, step):
    return OUT / "done" / f"{kind}_{cond}_s{step}.failed"


def patch_loading():
    """generate_n.load (Sampler, tloss) builds the EDM model when args.json says edm_precond"""
    sys.path.insert(0, str(m.SS))
    os.chdir(m.SS)
    import ncond.generate_n as gen
    from autoimp import model_skip

    gen.create_model = model_skip.create_model
    gen.load_pretrained = model_skip.load_pretrained


# ---------------------------------------------------------------- launch / drive

def start_driver(cond, host, uuid):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / f"gpu_{cond}.txt").write_text(f"{host} {uuid}\n")
    logf = OUT / "logs" / f"drive_{cond}.log"
    cmd = (f"cd {m.REPO} && setsid -f nohup {m.trs.PY} {SCRIPT} drive {cond} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"{cond}: driver on {host} {uuid}")


def launch(conds):
    lists = OUT / "lists/mem50.txt"
    if not lists.exists():
        lists.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(OLD / "lists/mem50.txt", lists)
    taken = m.running_gpus()
    for cond in conds:
        free = m.free_gpus(exclude=taken)
        if not free:
            raise SystemExit("no free passed A6000")
        start_driver(cond, *free[0])
        taken.add(free[0][1])
    return 0


def queue(conds):
    """(where the session is) start each condition's driver as soon as a passed A6000 is free; every 5 min"""
    waiting = [c for c in conds if not (OUT / f"gpu_{c}.txt").exists()]
    while waiting:
        free = m.free_gpus(exclude=m.running_gpus())
        if free:
            launch(waiting[:1])
            waiting = waiting[1:]
            continue
        time.sleep(300)
    log("queue: all started")
    return 0


def jobs(cond):
    out = []
    for step in m.STEPS:
        if model_path(cond, step).exists():
            if not m.done_path(cond, step).exists():
                out.append(("evalstep", step))
            if not tloss_path(cond, step).exists():
                out.append(("tloss", step))
    return [j for j in out if not failed(cond, *j).exists()]


def drive(cond, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4", "MEM_ARCH_OUT": str(OUT)}
    data = ["--save_dir", str(OUT / "runs" / cond), "--list", str(OUT / "lists/mem50.txt"),
            "--data_root", str(CONDS[cond]["root"]), *FLAGS, "--num_steps", str(m.TOTAL)]
    log(f"{cond} on {uuid} ({os.uname().nodename}), lr {LR}, from scratch, edm {CONDS[cond]['edm']}")
    if stop_file(cond).exists():
        log("STOP is there; not starting")
        return 1
    if not (OUT / "runs" / cond / "data.pt").exists():
        subprocess.run([m.trs.PY, "-m", "ncond.data_build_n", *data], cwd=m.SS, env=env, check=True)
    train = subprocess.Popen([m.trs.PY, str(SCRIPT), "train", cond, *data], cwd=m.SS, env=env)
    log(f"train pid {train.pid}")
    evaluating = current = None
    while True:
        code = train.poll()
        if evaluating is not None and evaluating.poll() is not None:
            if evaluating.returncode:
                log(f"{current} exited {evaluating.returncode}")
                path = failed(cond, *current)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(time.strftime("%m-%d %H:%M:%S") + "\n")
            evaluating = None
        if evaluating is None:
            todo = jobs(cond)
            if todo:
                current = todo[0]
                log(f"{current[0]} {current[1]}")
                evaluating = subprocess.Popen([m.trs.PY, str(SCRIPT), current[0], cond, str(current[1])],
                                              cwd=m.REPO, env=env)
        if code is not None and evaluating is None and not jobs(cond):
            reason = (OUT / f"stopped_{cond}.txt")
            if stop_file(cond).exists():
                log(f"stopped by STOP ({reason.read_text().strip() if reason.exists() else ''})")
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 2
            if code == 0:
                bad = sorted(p.name for p in (OUT / "done").glob(f"*{cond}*.failed"))
                log("all done" + (f"; failed {bad}" if bad else ""))
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 1 if bad else 0
            if code == 3:
                log("train yielded (another user on the GPU); moving")
                while True:
                    free = m.free_gpus(exclude=m.running_gpus() | {uuid})
                    if free:
                        start_driver(cond, *free[0])
                        return 0
                    log("no free passed A6000; retry in 5 min")
                    time.sleep(300)
            log(f"train exited {code}")
            return code
        time.sleep(30)


# ---------------------------------------------------------------- GPU measurements

def evalstep(cond, step):
    patch_loading()
    return m.evalstep(cond, step)


def tloss(cond, step):
    import torch

    patch_loading()
    from ncond.generate_n import load
    from utils import dist_util
    from utils.model_util import create_gaussian_diffusion

    dist_util.setup_dist(0)
    t0 = time.time()
    args, model = load(str(model_path(cond, step)))
    model.eval()
    diffusion = create_gaussian_diffusion(args)
    cache = torch.load(OUT / "runs" / cond / "data.pt")
    dev = dist_util.dev()
    assert len(cache["points"]) == 3 * len(m.items()) and cache["n"][:3] == list(m.NS)
    result = {"model": str(model_path(cond, step)), "lr": LR, "micro": ml.MICRO, "edm": CONDS[cond]["edm"], "t": {}}
    for t in ml.T_ALL:
        acc, count = {"loss": 0.0, "L1_points": 0.0, "LPIPS": 0.0}, 0
        for n in m.NS:
            idx = [i for i, k in enumerate(cache["n"]) if k == n]
            for b, k in enumerate(range(0, len(idx), ml.MICRO)):
                part = idx[k:k + ml.MICRO]
                x0 = torch.stack([cache["points"][i] for i in part]).to(dev)
                images = torch.stack([cache["images"][i] for i in part]).float().permute(0, 3, 1, 2).to(dev)
                feats = torch.stack([cache["features"][cache["feature_index"][i]] for i in part]).to(dev)
                noise = torch.stack([m.noise_for(i // 3, n, t, x0.shape[1:]) for i in part]).to(dev)
                tt = torch.full((len(part),), t, dtype=torch.long, device=dev)
                torch.manual_seed(100_003 * t + 101 * n + b)  # the LPIPS augmentation, as memorize50_lr
                with torch.no_grad():
                    terms = diffusion.training_losses(model, x0, images, feats, tt, 0, 0, noise=noise)
                for key in acc:
                    acc[key] += float(terms[key].mean()) * len(part)
                count += len(part)
        result["t"][t] = {key: v / count for key, v in acc.items()}
    result["seconds"] = time.time() - t0
    tloss_path(cond, step).parent.mkdir(parents=True, exist_ok=True)
    tloss_path(cond, step).write_text(json.dumps(result, indent=1) + "\n")
    print(f"tloss {cond} {step}: {result['seconds']:.0f} s", flush=True)
    return 0


def edm_model(args):
    """SwiftSketchEDM without building the diffusion first (the same random numbers as model_n.create_model)"""
    from autoimp.model_skip import SwiftSketchEDM
    from diffusion.gaussian_diffusion import get_named_beta_schedule
    from utils.model_util import get_model_args

    betas = get_named_beta_schedule(args.noise_schedule, args.diffusion_steps, 1.0, args.cos_power)
    return SwiftSketchEDM(args.n_values, np.cumprod(1 - np.asarray(betas, dtype=np.float64)), **get_model_args(args))


def train(cond, argv):
    """ncond.train_n; for b_edm with args.edm_precond and edm_model (as autoimp.train_edm otherwise)"""
    patch_loading()
    from autoimp import model_skip
    from ncond import train_n

    if CONDS[cond]["edm"]:
        parse = train_n.parse

        def parse_edm():
            args = parse()
            args.edm_precond = True
            return args

        train_n.parse = parse_edm
        train_n.create_model = edm_model
        train_n.load_pretrained = model_skip.load_pretrained
    sys.argv = ["train_n", *argv]
    return train_n.main()


def check():
    """(GPU or CPU) a: the model of ncond.train_n; b: S^0 = x0 when F returns its target; both from the same init"""
    import torch

    patch_loading()
    from autoimp import model_skip
    from ncond import model_n
    from utils.fixseed import fixseed
    from utils.model_util import create_gaussian_diffusion
    import argparse

    base = json.loads((OLD / "runs/iii500/args.json").read_text())
    args = argparse.Namespace(**{**base, "device": 0, "use_wandb": 0})
    fixseed(args.seed)
    a = model_skip.create_model(args)
    fixseed(args.seed)
    plain = model_n.create_model(args)
    assert type(a) is type(plain) and all(torch.equal(p, q) for p, q in zip(a.state_dict().values(),
                                                                             plain.state_dict().values()))
    args.edm_precond = True
    fixseed(args.seed)
    b = edm_model(args)
    ref = model_skip.create_model(args)  # the iter02 builder: the same coefficients
    assert torch.allclose(ref.edm_skip, b.edm_skip) and torch.allclose(ref.edm_out, b.edm_out)
    shared = {k: v for k, v in b.state_dict().items() if k not in ("edm_skip", "edm_out")}
    assert all(torch.equal(shared[k], v) for k, v in a.state_dict().items()), "a and b start from other weights"
    ab = torch.as_tensor(create_gaussian_diffusion(args).alphas_cumprod, dtype=torch.float32)
    assert np.allclose(ab.numpy(), m.alphas_cumprod(), atol=1e-6)
    x0 = torch.randn(4, 16, 4, 2) * 0.9
    worst = 0.0
    for t in (0, 1, 5, 11, 25, 49):
        eps = torch.randn_like(x0)
        xt = ab[t].sqrt() * x0 + (1 - ab[t]).sqrt() * eps
        target_f = (x0 - b.edm_skip[t] * xt) / b.edm_out[t]
        worst = max(worst, float((b.edm_skip[t] * xt + b.edm_out[t] * target_f - x0).abs().max()))
    assert worst < 1e-5, worst
    print(f"check: a = ncond model, same init as b; b: S^0 = x0 for F = its target (max error {worst:.1e}); "
          f"c_skip t=1 {float(b.edm_skip[1]):.3f} c_out t=1 {float(b.edm_out[1]):.3f}")
    return 0


# ---------------------------------------------------------------- watch (CPU)

def diverged(rows):
    best, run = math.inf, 0
    for r in rows:
        v = float(r["loss"])
        if not math.isfinite(v):
            return f"loss {r['loss']} at step {r['step']}"
        if int(r["step"]) > DIVERGE_AFTER and v > DIVERGE_RATIO * best:
            run += 1
            if run >= DIVERGE_ROWS:
                return f"loss {v:.4f} > {DIVERGE_RATIO} x the lowest {best:.4f} for {DIVERGE_ROWS} rows, at step {r['step']}"
        else:
            run = 0
        best = min(best, v)
    return ""


def outline_drop(history, now):
    """history: [{n: R_out retention}] of the earlier save points; reason or ''"""
    if not history:
        return ""
    mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
    best = max(history, key=mean)
    if mean(best) - mean(now) >= OUT_DROP_MEAN:
        return f"R_out retention {mean(best) - mean(now):.3f} below the best save point (mean of n)"
    for n in now:
        top = max(h[n] for h in history)
        if top - now[n] >= OUT_DROP_ONE:
            return f"R_out retention {top - now[n]:.3f} below the best at n = {n}"
    return ""


def window_loss(rows, step, width=500):
    vs = [float(r["loss"]) for r in rows if step - width < int(r["step"]) <= step]
    return sum(vs) / len(vs) if vs else float("nan")


def t1_distance(cond, step):
    import torch

    rec = torch.load(OUT / "onestep" / cond / f"s{step}.pt")
    return float(np.mean(np.concatenate([m.stroke_distance(p, x0, SCALE_PX)
                                         for p, x0 in zip(rec["pred"][1], rec["x0"])])))


def converged(loss_prev, loss_now, t1_prev, t1_now):
    return (loss_prev - loss_now) / loss_prev < LOSS_GAIN and abs(t1_now - t1_prev) < T1_CHANGE


def watch():
    retention, t1 = {}, {}
    while True:
        active = False
        for cond in CONDS:
            if (OUT / f"stopped_{cond}.txt").exists():
                continue
            path = OUT / "runs" / cond / "loss.csv"
            rows = list(csv.DictReader(path.open())) if path.exists() else []
            reason = diverged(rows)
            for i, step in enumerate(m.STEPS):
                if reason or (cond, step) in retention or not m.done_path(cond, step).exists():
                    continue
                retention[(cond, step)] = r_out_retention(cond, step)
                t1[(cond, step)] = t1_distance(cond, step)
                log(f"{cond} {step}: R_out retention {retention[(cond, step)]}, t1 {t1[(cond, step)]:.2f} px, "
                    f"loss {window_loss(rows, step):.4f}")
                history = [retention[(cond, s)] for s in m.STEPS[:i] if (cond, s) in retention]
                reason = outline_drop(history, retention[(cond, step)])
                if reason:
                    reason = f"outline: {reason}, at step {step}"
                elif step in CONVERGE_AT and i and (cond, m.STEPS[i - 1]) in t1:
                    prev = m.STEPS[i - 1]
                    if converged(window_loss(rows, prev), window_loss(rows, step), t1[(cond, prev)], t1[(cond, step)]):
                        reason = (f"converged at {step}: loss {window_loss(rows, prev):.4f} -> "
                                  f"{window_loss(rows, step):.4f}, t1 {t1[(cond, prev)]:.2f} -> {t1[(cond, step)]:.2f} px")
            (OUT / "watch.json").write_text(json.dumps({f"{c}_s{s}": {"R_out": v, "t1_px": t1[(c, s)]}
                                                        for (c, s), v in retention.items()}) + "\n")
            if reason:
                stop_file(cond).write_text(reason + "\n")
                (OUT / f"stopped_{cond}.txt").write_text(time.strftime("%m-%d %H:%M:%S ") + reason + "\n")
                log(f"STOP {cond}: {reason}")
                continue
            if (OUT / f"gpu_{cond}.txt").exists() or not m.done_path(cond, m.STEPS[-1]).exists():
                active = True
        if not active:
            log("watch: nothing left to watch")
            return 0
        time.sleep(300)


def r_out_retention(cond, step, cache={}):
    """as memorize50_lr.r_out_retention, for these conditions (the V2 teacher)"""
    tss = __import__("teacher_stroke_spread")
    if "masks" not in cache:
        cache["masks"], cache["ref"] = tss.Masks(), {}
    out = {}
    for n in m.NS:
        s_sum = t_sum = 0.0
        for c, f in m.items():
            stem = Path(f).stem
            if (c, stem) not in cache["ref"]:
                cache["ref"][(c, stem)] = cache["masks"](c, stem)
            outline = {"outline": cache["ref"][(c, stem)]["outline"]}
            png = OUT / "gen" / cond / f"s{step}_g2.5" / c / stem / f"n{n}_s{m.SEED}_w5.png"
            key = ("t", CONDS[cond]["teacher"], c, stem, n)
            if key not in cache:
                tpng = m.trs.gen_dir("train", CONDS[cond]["teacher"]) / c / stem / f"n{n}_s0_w5.png"
                cache[key] = m.element_recalls(outline, tpng)["outline"]
            s_sum += m.element_recalls(outline, png)["outline"]
            t_sum += cache[key]
        out[n] = s_sum / t_sum
    return out


# ---------------------------------------------------------------- score (CPU)

def comparison():
    """gen R_elem / R_out retention (guidance 2.5) of a and b next to the fine-tuned (iii) 500 runs"""
    def table(path, cond):
        if not path.exists():
            return {}
        rows = [r for r in csv.DictReader(path.open()) if r["cond"] == cond]
        teacher = {n: {k: np.mean([float(r[k]) for r in rows if r["kind"] == "teacher" and int(r["n"]) == n])
                       for k in ("R_elem", "R_out")} for n in m.NS}
        out = {}
        for r in rows:
            if r["kind"] == "gen_g2.5":
                out.setdefault((int(r["step"]), int(r["n"])), []).append(r)
        res = {}
        for (s, n), rs in out.items():
            res[(s, n)] = tuple(np.mean([float(r[k]) for r in rs]) / teacher[n][k] for k in ("R_elem", "R_out"))
        return res

    runs = [("a 直接（一から、5e-5）", table(OUT / "per_image.csv", "a_direct")),
            ("b EDM（一から、5e-5）", table(OUT / "per_image.csv", "b_edm")),
            ("(iii) 500 微調整 2e-5", table(OLD / "per_image.csv", "iii500")),
            ("(iii) 500 微調整 1e-4", table(m.trs.EV / "memorize50_lr1e-4/per_image.csv", "iii500"))]
    steps = sorted({s for _, r in runs for s, _ in r})
    lines = ["## 生成の保持率の比較（guidance 2.5、精製なし）：R_elem の保持率（外形 R_out の保持率）", "",
             "微調整の 2 つはステップ 0 が (iii) 500 の重み。一からの 2 つは 1K から。", "",
             "| run | n | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + " |",
             "|---|---|" + "---|" * len(steps)]
    for name, r in runs:
        for n in m.NS:
            cells = [f"{r[(s, n)][0]:.2f}（{r[(s, n)][1]:.2f}）" if (s, n) in r else "" for s in steps]
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    return lines


def tloss_report():
    lines = ["# 一から学習した (a) 直接・(b) EDM の、ノイズの時刻ごとの学習の損失", "",
             "tools/memorize50_arch.py tloss。学習の 150 サンプル、t ごとに同じノイズ（memorize50_lr と同じ）、model は eval。"
             "損失 = L1_points + 0.2 LPIPS（学習と同じ。(b) は前処理の後の Ŝ⁰ で測る）。比は最後 ÷ 最初の保存点。", ""]
    for cond in CONDS:
        recs = {s: json.loads(tloss_path(cond, s).read_text()) for s in m.STEPS if tloss_path(cond, s).exists()}
        if not recs:
            continue
        steps = sorted(recs)
        head = " | ".join(f"{s // 1000}K" for s in steps)
        per = {s: {int(t): v["loss"] for t, v in recs[s]["t"].items()} for s in steps}
        lines += [f"## {cond}", "", f"| t | {head} | {steps[-1] // 1000}K ÷ {steps[0] // 1000}K |",
                  "|---|" + "---|" * (len(steps) + 1)]
        for t in ml.T_SHOW:
            lines.append(f"| {t} | " + " | ".join(f"{per[s][t]:.4f}" for s in steps) +
                         f" | {per[steps[-1]][t] / per[steps[0]][t]:.2f} |")
        bands = {s: ml.band_means(per[s]) for s in steps}
        for band in ml.BANDS:
            lines.append(f"| {band[0]}–{band[1]} | " + " | ".join(f"{bands[s][band]:.4f}" for s in steps) +
                         f" | {bands[steps[-1]][band] / bands[steps[0]][band]:.2f} |")
        lines += ["", "| t | 項 | " + head + " |", "|---|---|" + "---|" * len(steps)]
        for t in (1, 11, 49):
            for key in ("L1_points", "LPIPS"):
                lines.append(f"| {t} | {key} | " + " | ".join(f"{recs[s]['t'][str(t)][key]:.4f}" for s in steps) + " |")
        lines.append("")
    (OUT / "report_tloss.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report_tloss.md")


def score():
    m.score()
    tloss_report()
    text = (OUT / "report.md").read_text()
    (OUT / "report.md").write_text(text + "\n" + "\n".join(comparison()) + "\n")
    print(OUT / "report.md")
    return 0


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "launch":
        return launch(args)
    if cmd == "queue":
        return queue(args)
    if cmd == "drive":
        return drive(args[0], args[args.index("--gpu") + 1])
    if cmd == "evalstep":
        return evalstep(args[0], int(args[1]))
    if cmd == "tloss":
        return tloss(args[0], int(args[1]))
    if cmd == "watch":
        return watch()
    if cmd == "score":
        return score()
    if cmd == "train":
        return train(args[0], args[1:])
    if cmd == "check":
        return check()
    if cmd == "free":
        print(m.free_gpus(exclude=m.running_gpus()))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
