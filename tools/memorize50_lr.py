"""The 50-image memorization test again with lr 1e-4 (the user's request of 12/15), plus the training loss by the
time step of the noise. tools/memorize50.py with its OUT moved (MEM_OUT) and its lr changed; everything else as
there: the same 50 images (lists/mem50.txt, the same selection seed), (iii) 500 / (ii) 500 from their own
milestones/model000010000.pt (not the 10K of the lr 2e-5 run) with a new optimizer, 10,000 steps, batch 32
(micro 16), the same save points 0 1K 2K 3K 5K 10K, the same gen (guidance 2.5; 1.0 at 0 and 10K) and one-step
measurement (t = 1, 5, 11), the same score.

New: tloss COND STEP (GPU) -- the training loss (diffusion.training_losses: L1_points + LPIPS, with the LPIPS of
training) of the 150 training samples (50 images x n 16 24 32, the training cache) at every t = 0..49, the same
noise at every step (memorize50.noise_for(image, n, t)) and the LPIPS augmentation seeded by (t, n, batch);
the model in eval mode (no condition dropout: the loss.csv of training has the 10 % unconditional samples).
Batches of 16 of one n, as the micro batches of training; the loss of a batch is its mean (as in training),
the loss of t the mean over the batches weighted by their size -> OUT/tloss/<cond>_s<step>.json. Also for the
checkpoints of the lr 2e-5 run (memorize50/runs/, all kept) -> OUT/tloss_lr2e-5/, for comparison.

watch (CPU, run where the session is): every 5 min; writes runs/<cond>/STOP (train_n saves and exits 3; the
driver then stops instead of moving) and OUT/stopped_<cond>.txt when
  diverged    a loss of loss.csv is not finite, or 3 rows in a row above 1.3 x the first row (step 50), or
  outline     the R_out retention of gen (guidance 2.5) at a save point is 0.20 below that of step 0 (mean of
              n 16 24 32) or 0.25 below at one n (clearly more than the lr 2e-5 run, whose (ii) 500 fell
              1.01 0.92 0.91 -> 0.85 0.83 0.79 from 0 to 10K: memorize50/report.md).

    select | launch COND... | drive COND --gpu UUID | evalstep COND STEP | tloss COND STEP [--old]
    watch | score | free
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MEM_OUT", str(Path(__file__).resolve().parents[1] / "outputs/swiftsketch_eval/memorize50_lr1e-4"))
import memorize50 as m  # noqa: E402

m.OUT = Path(os.environ["MEM_OUT"])  # also when memorize50 was imported before (its OUT read at import)

LR = "1e-4"
assert m.TRAIN_FLAGS[-2] == "--lr"
m.TRAIN_FLAGS[-1] = LR
OUT = m.OUT
OLD = m.trs.EV / "memorize50"
assert OUT != OLD
SCRIPT = Path(__file__).resolve()
T_ALL = tuple(range(50))
T_SHOW = (0, 1, 5, 11, 25, 49)
BANDS = ((0, 4), (5, 14), (15, 29), (30, 49))
MICRO = 16
DIVERGE_RATIO, DIVERGE_ROWS = 1.3, 3
OUT_DROP_MEAN, OUT_DROP_ONE = 0.20, 0.25  # the lr 2e-5 run: (ii) 500 0 -> 10K mean 0.12, 0.16 at n = 16
log = m.log


def tloss_path(cond, step, old=False):
    return OUT / ("tloss_lr2e-5" if old else "tloss") / f"{cond}_s{step}.json"


def stop_file(cond):
    return m.run_dir(cond) / "STOP"


# ---------------------------------------------------------------- selection: the same 50 images

def select():
    code = m.select()
    old, new = (OLD / "lists/mem50.txt").read_text(), (OUT / "lists/mem50.txt").read_text()
    if old != new:
        raise SystemExit("the selection differs from the lr 2e-5 run")
    print("the same 50 images as", OLD / "lists/mem50.txt")
    return code


# ---------------------------------------------------------------- launch / drive (as memorize50, this script)

def start_driver(cond, host, uuid):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / f"gpu_{cond}.txt").write_text(f"{host} {uuid}\n")
    logf = OUT / "logs" / f"drive_{cond}.log"
    cmd = (f"cd {m.REPO} && MEM_OUT={OUT} setsid -f nohup {m.trs.PY} {SCRIPT} drive {cond} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"{cond}: driver on {host} {uuid}")


def launch(conds):
    taken = m.running_gpus()
    for cond in conds:
        free = m.free_gpus(exclude=taken)
        if not free:
            raise SystemExit("no free passed A6000")
        host, uuid = free[0]
        start_driver(cond, host, uuid)
        taken.add(uuid)
    return 0


def jobs(cond):
    """the evaluations still to do, in order: (kind, step, old)"""
    out = []
    for step in m.STEPS:
        if m.model_path(cond, step).exists():
            if not m.done_path(cond, step).exists():
                out.append(("evalstep", step, False))
            if not tloss_path(cond, step).exists():
                out.append(("tloss", step, False))
    for step in m.STEPS[1:]:  # the lr 2e-5 checkpoints, after the new ones (step 0 is the same weights)
        if not tloss_path(cond, step, True).exists():
            out.append(("tloss", step, True))
    return [j for j in out if not failed(cond, *j).exists()]


def failed(cond, kind, step, old):
    return OUT / "done" / f"{kind}_{cond}_s{step}{'_old' if old else ''}.failed"


def drive(cond, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4", "MEM_OUT": str(OUT)}
    base = [m.trs.PY, "-m"]
    data = ["--save_dir", str(m.run_dir(cond)), "--list", str(OUT / "lists/mem50.txt"),
            "--data_root", str(m.CONDS[cond]["root"]), *m.TRAIN_FLAGS]
    init = ["--init_checkpoint", str(m.model_path(cond, 0)), "--num_steps", str(m.TOTAL)]
    log(f"{cond} on {uuid} ({os.uname().nodename}), lr {LR}")
    if stop_file(cond).exists():
        log("STOP is there; not starting")
        return 1
    if not (m.run_dir(cond) / "data.pt").exists():
        subprocess.run(base + ["ncond.data_build_n", *data, *init], cwd=m.SS, env=env, check=True)
    train = subprocess.Popen(base + ["ncond.train_n", *data, *init], cwd=m.SS, env=env)
    log(f"train_n pid {train.pid}")
    evaluating, current = None, None
    while True:
        code = train.poll()
        if evaluating is not None and evaluating.poll() is not None:
            if evaluating.returncode:
                log(f"{current} exited {evaluating.returncode}")
                path = failed(cond, *current)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_text(time.strftime("%m-%d %H:%M:%S") + "\n")
            evaluating = None
        if evaluating is None:
            todo = jobs(cond)
            if stop_file(cond).exists():
                todo = []
            if todo:
                current = todo[0]
                kind, step, old = current
                log(f"{kind} {step}{' (lr 2e-5)' if old else ''}")
                evaluating = subprocess.Popen([m.trs.PY, str(SCRIPT), kind, cond, str(step)] +
                                              (["--old"] if old else []), cwd=m.REPO, env=env)
        if code is not None and evaluating is None:
            if stop_file(cond).exists():
                log(f"stopped by STOP ({(OUT / f'stopped_{cond}.txt').read_text().strip() if (OUT / f'stopped_{cond}.txt').exists() else ''})")
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 2
            todo = jobs(cond)
            if code == 0 and not todo:
                bad = sorted(p.name for p in (OUT / "done").glob(f"*{cond}*.failed"))
                log("all done" + (f"; failed {bad}" if bad else ""))
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 1 if bad else 0
            if code == 3:
                log("train_n yielded (another user on the GPU); moving")
                while True:
                    free = m.free_gpus(exclude=m.running_gpus() | {uuid})
                    if free:
                        start_driver(cond, *free[0])
                        return 0
                    log("no free passed A6000; retry in 5 min")
                    time.sleep(300)
            if code != 0:
                log(f"train_n exited {code}")
                return code
        time.sleep(30)


# ---------------------------------------------------------------- loss by time step (GPU)

def band_means(per_t):
    """{(lo, hi): mean of the losses of t in lo..hi} over the t present"""
    out = {}
    for lo, hi in BANDS:
        vs = [per_t[t] for t in range(lo, hi + 1) if t in per_t]
        out[(lo, hi)] = sum(vs) / len(vs) if vs else float("nan")
    return out


def tloss(cond, step, old=False):
    import torch

    sys.path.insert(0, str(m.SS))
    os.chdir(m.SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    from ncond.generate_n import load
    from utils.model_util import create_gaussian_diffusion

    path = (OLD / "runs" / cond / f"model{step:09d}.pt") if old and step else m.model_path(cond, step)
    t0 = time.time()
    args, model = load(str(path))
    model.eval()
    diffusion = create_gaussian_diffusion(args)  # its loss_func: the Loss of training, with LPIPS
    cache = torch.load((OLD if old else OUT) / "runs" / cond / "data.pt")
    dev = dist_util.dev()
    rows = m.items()
    assert len(cache["points"]) == 3 * len(rows) and cache["n"][:3] == list(m.NS)
    result = {"model": str(path), "lr": "2e-5" if old else LR, "micro": MICRO, "t": {}}
    for t in T_ALL:
        acc = {"loss": 0.0, "L1_points": 0.0, "LPIPS": 0.0}
        count = 0
        for n in m.NS:
            idx = [i for i, k in enumerate(cache["n"]) if k == n]
            for b, k in enumerate(range(0, len(idx), MICRO)):
                part = idx[k:k + MICRO]
                x0 = torch.stack([cache["points"][i] for i in part]).to(dev)
                images = torch.stack([cache["images"][i] for i in part]).float().permute(0, 3, 1, 2).to(dev)
                feats = torch.stack([cache["features"][cache["feature_index"][i]] for i in part]).to(dev)
                noise = torch.stack([m.noise_for(i // 3, n, t, x0.shape[1:]) for i in part]).to(dev)
                tt = torch.full((len(part),), t, dtype=torch.long, device=dev)
                torch.manual_seed(100_003 * t + 101 * n + b)  # the LPIPS augmentation
                with torch.no_grad():
                    terms = diffusion.training_losses(model, x0, images, feats, tt, 0, 0, noise=noise)
                for key in acc:
                    acc[key] += float(terms[key].mean()) * len(part)
                count += len(part)
        result["t"][t] = {key: v / count for key, v in acc.items()}
    result["seconds"] = time.time() - t0
    dest = tloss_path(cond, step, old)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=1) + "\n")
    print(f"tloss {cond} {step} {'lr 2e-5' if old else ''}: {result['seconds']:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------- watch (CPU)

def diverged(rows):
    """reason or '' from the rows of loss.csv"""
    if not rows:
        return ""
    first = float(rows[0]["loss"])
    run = 0
    for r in rows:
        v = float(r["loss"])
        if not math.isfinite(v):
            return f"loss {r['loss']} at step {r['step']}"
        run = run + 1 if v > DIVERGE_RATIO * first else 0
        if run >= DIVERGE_ROWS:
            return f"loss {v:.4f} > {DIVERGE_RATIO} x {first:.4f} (step 50) for {DIVERGE_ROWS} rows, at step {r['step']}"
    return ""


def outline_drop(ret0, ret):
    """reason or '' from {n: R_out retention} at step 0 and at a save point"""
    drops = {n: ret0[n] - ret[n] for n in ret0}
    mean_drop = sum(drops.values()) / len(drops)
    if mean_drop >= OUT_DROP_MEAN:
        return f"R_out retention {mean_drop:.3f} below step 0 (mean of n)"
    worst = max(drops, key=drops.get)
    if drops[worst] >= OUT_DROP_ONE:
        return f"R_out retention {drops[worst]:.3f} below step 0 at n = {worst}"
    return ""


def r_out_retention(cond, step, cache={}):
    from pathlib import Path as P

    spec = m.CONDS[cond]
    tss = __import__("teacher_stroke_spread")
    if "masks" not in cache:
        cache["masks"] = tss.Masks()
        cache["ref"] = {}
    out = {}
    for n in m.NS:
        s_sum = t_sum = 0.0
        for c, f in m.items():
            stem = P(f).stem
            if (c, stem) not in cache["ref"]:
                cache["ref"][(c, stem)] = cache["masks"](c, stem)
            outline = {"outline": cache["ref"][(c, stem)]["outline"]}
            png = OUT / "gen" / cond / f"s{step}_g2.5" / c / stem / f"n{n}_s{m.SEED}_w5.png"
            tpng = m.trs.gen_dir("train", spec["teacher"]) / c / stem / f"n{n}_s0_w5.png"
            key = ("t", cond, c, stem, n)
            if key not in cache:
                cache[key] = m.element_recalls(outline, tpng)["outline"]
            s_sum += m.element_recalls(outline, png)["outline"]
            t_sum += cache[key]
        out[n] = s_sum / t_sum
    return out


def watch():
    import csv

    checked = {}
    while True:
        active = False
        for cond in m.CONDS:
            if (OUT / f"stopped_{cond}.txt").exists():
                continue
            loss_csv = m.run_dir(cond) / "loss.csv"
            rows = list(csv.DictReader(loss_csv.open())) if loss_csv.exists() else []
            reason = diverged(rows)
            if not reason:
                for step in m.STEPS:
                    if (cond, step) in checked or not m.done_path(cond, step).exists():
                        continue
                    checked[(cond, step)] = r_out_retention(cond, step)
                    log(f"{cond} step {step}: R_out retention {checked[(cond, step)]}")
                    if step and (cond, 0) in checked:
                        reason = outline_drop(checked[(cond, 0)], checked[(cond, step)])
                        if reason:
                            reason += f", at step {step}"
                            break
            (OUT / "watch.json").write_text(json.dumps({f"{c}_s{s}": v for (c, s), v in checked.items()}) + "\n")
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


# ---------------------------------------------------------------- report of the loss by t (CPU)

def tloss_report():
    lines = ["# 50 枚の学習の損失：ノイズの時刻ごと", "",
             f"tools/memorize50_lr.py tloss。学習の 150 サンプル（50 枚 × n = 16・24・32）、t ごとに同じノイズ、"
             f"model は eval（条件の落としなし）。損失 = L1_points + LPIPS（学習と同じ）。lr {LR} の run と、"
             "比較に lr 2e-5 の run（memorize50/runs/）。", ""]
    for cond in m.CONDS:
        for old in (False, True):
            recs = {s: json.loads(tloss_path(cond, s, old and s > 0).read_text()) for s in m.STEPS
                    if tloss_path(cond, s, old and s > 0).exists()}  # step 0: the same weights in both
            if not recs:
                continue
            steps = sorted(recs)
            lines += [f"## {cond}、lr {'2e-5' if old else LR}", "",
                      "| t | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + f" | {steps[-1] // 1000}K ÷ 0 |",
                      "|---|" + "---|" * (len(steps) + 1)]
            per = {s: {int(t): v["loss"] for t, v in recs[s]["t"].items()} for s in steps}
            for t in T_SHOW:
                cells = [f"{per[s][t]:.4f}" for s in steps]
                ratio = per[steps[-1]][t] / per[0][t] if 0 in per else float("nan")
                lines.append(f"| {t} | " + " | ".join(cells) + f" | {ratio:.2f} |")
            bands = {s: band_means(per[s]) for s in steps}
            for band in BANDS:
                cells = [f"{bands[s][band]:.4f}" for s in steps]
                ratio = bands[steps[-1]][band] / bands[0][band] if 0 in bands else float("nan")
                lines.append(f"| {band[0]}–{band[1]} | " + " | ".join(cells) + f" | {ratio:.2f} |")
            lines.append("")
            lines += ["L1_points ／ LPIPS（t = 1・11・49）", "",
                      "| t | 項 | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + " |",
                      "|---|---|" + "---|" * len(steps)]
            for t in (1, 11, 49):
                for key in ("L1_points", "LPIPS"):
                    lines.append(f"| {t} | {key} | " + " | ".join(f"{recs[s]['t'][str(t)][key]:.4f}" for s in steps)
                                 + " |")
            lines.append("")
    (OUT / "report_tloss.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report_tloss.md")
    return 0


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "select":
        return select()
    if cmd == "launch":
        return launch(args)
    if cmd == "drive":
        return drive(args[0], args[args.index("--gpu") + 1])
    if cmd == "evalstep":
        return m.evalstep(args[0], int(args[1]))
    if cmd == "tloss":
        return tloss(args[0], int(args[1]), "--old" in args)
    if cmd == "watch":
        return watch()
    if cmd == "score":
        m.score()
        return tloss_report()
    if cmd == "tloss_report":
        return tloss_report()
    if cmd == "free":
        print(m.free_gpus(exclude=m.running_gpus()))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
