"""eye_zoom_train, continued (the user's request of 2026-12-22): GPU.

1. ext20k/: Z and C continued from their 10K checkpoints to 20K (the same arguments, learning rate and seed; the
   resume path of ncond.train_n, as after a yield: fixseed(seed) again, the epoch's batch order from its start, the
   zoom draws seeded by the global step). The 10K model / opt are symlinked into new run directories, with a copy of
   args.json whose save_dir is the new one; the 10K runs stay untouched. Evaluated at 15K and 20K as the 10K models
   (opt120, n = 16 / 24 / 32, x1 and eye x2 with the 64-point inverse, no refinement), by eye_zoom_train.evaljob
   with its output directory set to ext20k/.
2. eye_pred/: a small network that predicts the eye centres (at most 2), their radius and whether the image has
   eyes from the stored CLIP features (1024 x 14 x 14, the ones SwiftSketch is conditioned on). Targets: the SAM 3
   eye components of the 3,000 training images (eye_zoom_train/train_eyes.json; the 2 largest). Heads on a 56 x 56
   grid: a centre heatmap (CenterNet focal loss on Gaussians), a sub-cell offset and the log radius; a presence head
   on the pooled features. 10 % of the training images for validation (epoch choice, the second-eye threshold).
   Then Z 10K generates with eye x2 at the predicted centres (eye_zoom_train.evaljob reading the predicted warps).

  python tools/eye_zoom_ext.py sched            (npalgpu05, setsid nohup; every 5 min)
  python tools/eye_zoom_ext.py train Z|C --gpu UUID / eval Z15000 --gpu UUID / eyenet --gpu UUID / eyegen --gpu UUID
  python tools/eye_zoom_ext.py score | report   (CPU)
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_zoom as ez  # noqa: E402
import eye_zoom_train as ezt  # noqa: E402
import train_refine_stages as trs  # noqa: E402

BASE = ezt.OUT
EXT = BASE / "ext20k"
EP = BASE / "eye_pred"
REPO = trs.REPO
TOTAL = 20000
FROM = 10000
EVALS = ("Z15000", "Z20000", "C15000", "C20000")
GRID = 56
CELL = ez.CANVAS / GRID
MAX_EYES = 2


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- state

def state(kind, name):
    d = (EP if kind in ("eyenet", "eyegen") else EXT) / "state"
    d.mkdir(parents=True, exist_ok=True)
    # eyegen runs eye_zoom_train.evaljob, which writes eval_<name>.* into its OUT/state (= EP/state)
    return d / (f"eval_{name}" if kind == "eyegen" else f"{kind}_{name}")


def done(kind, name):
    return state(kind, name).with_suffix(".done").exists()


def alive(kind, name):
    p = state(kind, name).with_suffix(".running")
    return p.exists() and time.time() - p.stat().st_mtime < 600


def jobs():
    return ([("train", r) for r in ezt.RUNS] + [("eval", m) for m in EVALS] + [("eyenet", "net"), ("eyegen", "Z10000")])


def ready(kind, name):
    if kind in ("train", "eyenet"):
        return True
    if kind == "eyegen":
        return done("eyenet", "net")
    run, step = name[0], int(name[1:])
    return (EXT / "runs" / run / f"model{step:09d}.pt").exists() and \
        (done("train", run) or (EXT / "runs" / run / f"model{step + 1000:09d}.pt").exists())


def launch(kind, name, host, uuid):
    logf = (EP if kind in ("eyenet", "eyegen") else EXT) / "logs" / f"{kind}_{name}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    state(kind, name).with_suffix(".running").write_text(f"{host} {uuid} launched {time.strftime('%F %T')}\n")
    cmd = (f"cd {REPO} && setsid -f nohup {trs.PY} tools/eye_zoom_ext.py {kind} {name} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"launch {kind} {name} on {host} {uuid}")


def sched():
    """every 5 min: start the ready jobs on free passed GPUs (at most MAX_GPUS of ours); jobs yield by themselves"""
    while True:
        todo = [(k, n) for k, n in jobs() if not done(k, n)]
        if not todo:
            log("all jobs done")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
            for c in ("score", "report"):
                subprocess.run([trs.PY, str(Path(__file__).resolve()), c], cwd=REPO, env=env)
            return 0
        running = [(k, n) for k, n in todo if alive(k, n)]
        ours = {state(k, n).with_suffix(".running").read_text().split()[1] for k, n in running}
        free = sorted([(-t, h, u) for u, (h, f, t) in ezt.gpu_state().items() if f and u not in ours])
        for k, n in todo:
            if alive(k, n) or not ready(k, n):
                continue
            pool = [x for x in free if -x[0] >= 40] if k == "train" else sorted(free, reverse=True)
            if not pool or len(ours) >= ezt.MAX_GPUS:
                continue
            pick = pool[0]
            free.remove(pick)
            launch(k, n, pick[1], pick[2])
            ours.add(pick[2])
        log(f"scan: running {running}; free {len(free)}")
        time.sleep(300)


def heartbeat(kind, name, uuid):
    state(kind, name).with_suffix(".running").write_text(f"{os.uname().nodename} {uuid} {time.strftime('%F %T')}\n")


# ---------------------------------------------------------------- 1. training to 20K

def prepare_run(run):
    """EXT/runs/<run>: the 10K model / opt as symlinks, data.pt as eye_zoom_train, args.json with the new save_dir"""
    src, dst = BASE / "runs" / run, EXT / "runs" / run
    dst.mkdir(parents=True, exist_ok=True)
    for f in (f"model{FROM:09d}.pt", f"opt{FROM:09d}.pt"):
        if not (dst / f).exists():
            os.symlink(src / f, dst / f)
    if not (dst / "data.pt").exists():
        os.symlink(ezt.CACHE_3000, dst / "data.pt")
    if not (dst / "args.json").exists():
        a = json.loads((src / "args.json").read_text())
        a["save_dir"] = str(dst)
        (dst / "args.json").write_text(json.dumps(a, indent=4, sort_keys=True))
    return dst


def train(run, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4"}
    save = prepare_run(run)
    local = Path("/tmp/takei_eye_zoom_train/masked_3000.npy")
    src = BASE / "masked_3000.npy"
    if not local.exists() or local.stat().st_size != src.stat().st_size:
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local.with_suffix(".tmp"))
        os.replace(local.with_suffix(".tmp"), local)
    cmd = [trs.PY, "-m", "ncond.train_zoom", "--save_dir", str(save), "--list", str(ezt.FULL),
           "--data_root", str(ezt.ROOT), *ezt.TRAIN_FLAGS, "--init_checkpoint", str(ezt.INIT),
           "--num_steps", str(TOTAL), "--zoom_prob", str(ezt.RUNS[run]), "--zoom_min", "1.5", "--zoom_max", "3.0",
           "--eyes", str(BASE / "train_eyes.json"), "--masked", str(local)]
    log(f"train {run} on {os.uname().nodename} {uuid}")
    p = subprocess.Popen(cmd, cwd=trs.SS, env=env)
    while p.poll() is None:
        heartbeat("train", run, uuid)
        time.sleep(60)
    log(f"train {run} exited {p.returncode}")
    if p.returncode == 0 and (save / f"model{TOTAL:09d}.pt").exists():
        state("train", run).with_suffix(".done").write_text(time.strftime("%F %T\n"))
    state("train", run).with_suffix(".running").unlink(missing_ok=True)
    return p.returncode


def evaljob(name, uuid):
    """eye_zoom_train.evaljob with its outputs (gen, featcheck, state) under EXT and the models of EXT/runs"""
    ezt.OUT = EXT
    return ezt.evaljob(name, uuid)


# ---------------------------------------------------------------- 2. eye centres from the CLIP features

def targets(eyes):
    """the 2 largest eye components: [(x, y, radius)] in the 512 frame"""
    e = sorted(eyes, key=lambda x: -x["area"])[:MAX_EYES]
    return [(x["centre"][0], x["centre"][1], x["radius"]) for x in e]


def build_net():
    import torch.nn as nn

    class EyeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(1024, 256, 1), nn.ReLU(), nn.Dropout2d(0.1),
                                      nn.Conv2d(256, 128, 3, padding=1), nn.ReLU())
            self.up = nn.Sequential(nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                                    nn.Conv2d(128, 64, 3, padding=1), nn.ReLU())
            self.head = nn.Conv2d(64, 4, 1)  # heatmap logit, offset x / y, log radius
            self.presence = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))
            self.head.bias.data[0] = -4.0

        def forward(self, f):
            h = self.stem[0](f)
            p = self.presence(h)
            out = self.head(self.up(self.stem[1:](h)))
            return out, p[:, 0]

    return EyeNet()


def gt_maps(tg, sigma=1.0):
    """heatmap target (GRID x GRID), offset / log radius targets and their mask at the centre cells"""
    hm = np.zeros((GRID, GRID), np.float32)
    reg = np.zeros((3, GRID, GRID), np.float32)
    mask = np.zeros((GRID, GRID), np.float32)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    for x, y, r in tg:
        gx, gy = x / CELL - 0.5, y / CELL - 0.5
        ix, iy = int(np.clip(round(gx), 0, GRID - 1)), int(np.clip(round(gy), 0, GRID - 1))
        hm = np.maximum(hm, np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sigma ** 2)))
        reg[:, iy, ix] = (gx - ix, gy - iy, np.log(r))
        mask[iy, ix] = 1
    return hm, reg, mask


def focal(logit, gt):
    import torch

    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg).sum()
    return (lp + ln) / pos.sum().clamp(min=1)


def decode(out, pres, tau):
    """[(present prob, [(x, y, radius, score)])] per image; the top peak, and the second if its score >= tau"""
    import torch
    import torch.nn.functional as F

    hm = torch.sigmoid(out[:, 0])
    peak = hm * (F.max_pool2d(hm[:, None], 3, 1, 1)[:, 0] == hm)
    res = []
    for b in range(hm.shape[0]):
        s, idx = peak[b].flatten().topk(MAX_EYES)
        eyes = []
        for j, (sc, i) in enumerate(zip(s.tolist(), idx.tolist())):
            if j > 0 and sc < tau:
                break
            iy, ix = divmod(i, GRID)
            ox, oy, lr = out[b, 1:, iy, ix].tolist()
            eyes.append(((ix + ox + 0.5) * CELL, (iy + oy + 0.5) * CELL,
                         float(np.clip(np.exp(lr), 24, 128)), sc))
        res.append((float(torch.sigmoid(pres[b])), eyes))
    return res


def load_features(rows, root):
    sys.path.insert(0, str(trs.SS))
    import utils.sketch_utils as su

    return np.stack([np.asarray(su.load_entry(str(root / c / f))[ez.FEATURES_KEY], np.float16) for c, f in rows])


def match(gt, pred):
    """greedy nearest matching: [(gt index, distance)] for each gt (inf when no prediction is left)"""
    left = list(range(len(pred)))
    out = []
    for g in gt:
        if not left:
            out.append(float("inf"))
            continue
        d = [np.hypot(pred[j][0] - g[0], pred[j][1] - g[1]) for j in left]
        k = int(np.argmin(d))
        out.append(float(d[k]))
        left.pop(k)
    return out


def eyenet(uuid):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import threading

    import torch

    stop = threading.Event()

    def beat():
        while not stop.is_set():
            heartbeat("eyenet", "net", uuid)
            stop.wait(60)

    threading.Thread(target=beat, daemon=True).start()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    EP.mkdir(parents=True, exist_ok=True)
    info = json.loads((BASE / "train_eyes.json").read_text())
    rows = [(e["class"], e["file"]) for e in info]
    cache = EP / "train_features.npy"
    if not cache.exists():
        np.save(EP / "train_features.tmp.npy", load_features(rows, ezt.ROOT))
        os.replace(EP / "train_features.tmp.npy", cache)
    feats = np.load(cache, mmap_mode="r")
    tg = [targets(e["eye"]) if not e["error"] else [] for e in info]
    maps = [gt_maps(t) for t in tg]
    hm = torch.from_numpy(np.stack([m[0] for m in maps]))
    reg = torch.from_numpy(np.stack([m[1] for m in maps]))
    msk = torch.from_numpy(np.stack([m[2] for m in maps]))
    has = torch.tensor([float(len(t) > 0) for t in tg])
    perm = np.random.default_rng(0).permutation(len(info))
    val, tr = perm[:300], perm[300:]
    X = torch.from_numpy(np.asarray(feats)).float()
    net = build_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs, bs = 40, 64
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist, best = [], (np.inf, None)

    def losses(idx, train=True):
        idx = torch.from_numpy(np.asarray(idx))
        x = X[idx].to(dev)
        out, p = net(x)
        h, r, m = hm[idx].to(dev), reg[idx].to(dev), msk[idx].to(dev)
        lh = focal(out[:, 0], h)
        lr = (((out[:, 1:] - r).abs().sum(1)) * m).sum() / m.sum().clamp(min=1)
        lp = torch.nn.functional.binary_cross_entropy_with_logits(p, has[idx].to(dev))
        return lh + lr + lp, (lh.item(), lr.item(), lp.item())

    for ep in range(epochs):
        net.train()
        order = np.random.default_rng(ep).permutation(tr)
        tl = []
        for k in range(0, len(order), bs):
            loss, parts = losses(order[k:k + bs])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(parts)
        sch.step()
        net.eval()
        with torch.no_grad():
            vl = [losses(val[k:k + 100])[1] for k in range(0, len(val), 100)]
        v = float(np.sum(np.mean(vl, axis=0)))
        hist.append({"epoch": ep + 1, "train": float(np.sum(np.mean(tl, axis=0))), "val": v,
                     **{f"val_{n}": float(x) for n, x in zip(("heat", "reg", "presence"), np.mean(vl, axis=0))}})
        log(f"eyenet epoch {ep + 1}: train {hist[-1]['train']:.4f} val {v:.4f}")
        if v < best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, ep + 1)
        if ezt.other_users(uuid):
            log(f"eyenet: another user on {uuid}; yield (restarts from scratch, ~minutes)")
            stop.set()
            state("eyenet", "net").with_suffix(".running").unlink(missing_ok=True)
            return 3
    net.load_state_dict(best[1])
    torch.save(best[1], EP / "eyenet.pt")
    with (EP / "train_log.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    net.eval()

    def predict(x, tau):
        res = []
        with torch.no_grad():
            for k in range(0, len(x), 100):
                out, p = net(torch.from_numpy(np.asarray(x[k:k + 100])).float().to(dev))
                res += decode(out.cpu(), p.cpu(), tau)
        return res

    # the second-eye threshold on the validation images: the most matched eyes (within one radius / 3 of the
    # long side, i.e. the component's long side) minus unmatched predictions
    scores = {}
    for tau in np.round(np.arange(0.05, 0.96, 0.05), 2):
        pr = predict(feats[val], tau)
        sc = 0
        for i, (pp, eyes) in zip(val, pr):
            gt = tg[i]
            pe = eyes if pp >= 0.5 else []
            d = match([(x, y) for x, y, _ in gt], pe)
            hit = sum(dd <= r / 3 for dd, (_, _, r) in zip(d, gt))
            sc += hit - (len(pe) - hit)
        scores[float(tau)] = sc
    tau = max(scores, key=lambda t: (scores[t], -t))
    rows_h = trs.items("heldout")
    ho = load_features(rows_h, trs.data_root("heldout"))
    pr = predict(ho, tau)
    preds = {}
    for (c, f), (pp, eyes) in zip(rows_h, pr):
        s = Path(f).stem
        keep = eyes if pp >= 0.5 else []
        preds[s] = {"class": c, "present_prob": pp,
                    "eye": [{"centre": [x, y], "radius": r, "score": sc} for x, y, r, sc in keep]}
        w = EP / "warps" / c / f"{s}.json"
        w.parent.mkdir(parents=True, exist_ok=True)
        w.write_text(json.dumps({"eye": preds[s]["eye"]}))
    vpr = predict(feats[val], tau)
    (EP / "pred_opt120.json").write_text(json.dumps(preds, indent=1))
    (EP / "pred_val.json").write_text(json.dumps(
        {info[i]["file"]: {"present_prob": pp, "eye": [list(e) for e in eyes], "gt": tg[i]}
         for i, (pp, eyes) in zip(val, vpr)}, indent=1))
    (EP / "eyenet_meta.json").write_text(json.dumps(
        {"best_epoch": best[2], "tau": tau, "tau_scores": scores, "host": os.uname().nodename, "gpu": uuid,
         "train_images": len(tr), "val_images": len(val)}, indent=1))
    stop.set()
    state("eyenet", "net").with_suffix(".done").write_text(time.strftime("%F %T\n"))
    state("eyenet", "net").with_suffix(".running").unlink(missing_ok=True)
    return 0


def eyegen(name, uuid):
    """eye_zoom_train.evaljob of Z 10K, eye x2 only, with the predicted warps (EP/warps) and outputs under EP"""
    model = ezt.model_path(name)
    ezt.OUT = EP
    ez.OUT = EP  # evaljob reads its warps from ez.OUT / "warps"
    ezt.CONDS = ("eye2",)
    ezt.model_path = lambda _name: model
    return ezt.evaljob(name, uuid)


# ---------------------------------------------------------------- scoring and report (CPU)

def score(workers=8):
    import data_scale as ds

    os.chdir(REPO)
    for out, keys in ((EXT / "scores.csv", [(m, c, EXT / "gen" / m / c) for m in EVALS for c in ezt.CONDS]),
                      (EP / "scores.csv", [("Z10000", "eye2", EP / "gen" / "Z10000" / "eye2")])):
        if out.exists():
            continue
        jobs_ = []
        for m, cond, d in keys:
            for c, f in trs.items("heldout"):
                s = Path(f).stem
                for n in ezt.NS:
                    jobs_.append(((f"{m}|{cond}", "raw"), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"),
                                                         str(d / c / s / f"n{n}.svg"))))
        with Pool(workers) as pool:
            rows = list(pool.imap(ez.measure_job, jobs_, chunksize=8))
        f4s = {}
        for r in rows:
            key = (r["cond"], int(r["n"]))
            if key not in f4s:
                m, cond = r["cond"].split("|")
                f4s[key] = ez.f4(out.parent / "gen" / m / cond, r["n"])
            r["F4"] = f4s[key].get(r["sample"], "")
        ds.write_rows(out, rows)
        log(f"score {out}: {len(rows)} rows")


def boot(x, reps=2000):
    r = np.random.default_rng(0)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(reps)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def num(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


def per_key(rows, cond, col):
    return {(r["sample"], r["n"]): num(r[col]) for r in rows if r["cond"] == cond and not np.isnan(num(r[col]))}


def diffs(rows, a, b, col, teacher=None):
    """mean difference a - b of col over the shared (sample, n) and its bootstrap 95 % interval; with teacher
    {(sample, n): value}: the difference of the retentions sum(a) / sum(teacher) - sum(b) / sum(teacher)"""
    A, B = per_key(rows, a, col), per_key(rows, b, col)
    keys = sorted(set(A) & set(B) & (set(teacher) if teacher else set(A)))
    x = np.array([A[k] for k in keys])
    y = np.array([B[k] for k in keys])
    if teacher is None:
        d = x - y
        return d.mean(), *boot(d), len(d)
    t = np.array([teacher[k] for k in keys])
    est = (x.sum() - y.sum()) / t.sum()
    r = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = r.integers(0, len(keys), len(keys))
        bs.append((x[i].sum() - y[i].sum()) / t[i].sum())
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(keys)


def report():
    rows = list(csv.DictReader((BASE / "scores.csv").open())) + list(csv.DictReader((EXT / "scores.csv").open()))
    infos = {Path(p).stem: json.loads(Path(p).read_text()) for p in (ez.OUT / "warps").glob("*/*.json")}
    with_eyes = {s for s, i in infos.items() if i["eye"]}
    rows = [r for r in rows if r["sample"] in with_eyes]
    teacher = {(s, str(n)): num(r["eyes"]) for (_, s, n), r in ez.teacher_rows().items()
               if s in with_eyes and not np.isnan(num(r["eyes"]))}
    tr = ez.teacher_rows()
    md = ["# Z と C を 20K まで（eye_zoom_train/ext20k、2026-12-22）", "",
          "opt120 の目のある画像、n = 16・24・32、精製なし。目 ×2 は 64 点で逆変換。10K は eye_zoom_train の値。",
          "再現率は目の輪郭の再現率（4 px）の平均、保持率はその教師との比（合計どうし）。区間はサンプル×n のブートストラップ 2,000 回の 95%。", ""]
    for cond, title in (("eye2", "目 ×2"), ("x1", "×1")):
        md += [f"## {title}", "", "| ステップ | 再現率 Z | 再現率 C | 再現率 Z − C | 保持率 Z − C |", "|---|---|---|---|---|"]
        for st in (10000, 15000, 20000):
            z, c = f"Z{st}|{cond}", f"C{st}|{cond}"
            mz = np.mean(list(per_key(rows, z, "eyes").values()))
            mc = np.mean(list(per_key(rows, c, "eyes").values()))
            d = diffs(rows, z, c, "eyes")
            q = diffs(rows, z, c, "eyes", teacher)
            md.append(f"| {st // 1000}K | {mz:.3f} | {mc:.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | "
                      f"{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}] |")
        md += ["", f"件数：{d[3]}（画像×n）。", ""]
        md += ["| ステップ | 保持率 Z | 保持率 C | R_elem Z | R_elem C | F4 Z | F4 C |", "|---|---|---|---|---|---|---|"]
        for st in (10000, 15000, 20000):
            e = {k: ez.summary_of([r for r in rows if r["cond"] == f"{k}{st}|{cond}"], tr) for k in "ZC"}
            md.append(f"| {st // 1000}K | {e['Z']['eyes']:.2f} | {e['C']['eyes']:.2f} | {e['Z']['R_elem_4']:.2f} | "
                      f"{e['C']['R_elem_4']:.2f} | {e['Z']['F4']:.3f} | {e['C']['F4']:.3f} |")
        md.append("")
    (EXT / "report_tables.md").write_text("\n".join(md) + "\n")
    # 2. eye prediction
    preds = json.loads((EP / "pred_opt120.json").read_text())
    meta = json.loads((EP / "eyenet_meta.json").read_text())
    acc, dist, ratio, within, fp, npred = [], [], [], [], 0, 0
    for s, p in preds.items():
        gt = sorted(infos[s]["eye"], key=lambda x: -x["area"])[:MAX_EYES]
        acc.append((len(p["eye"]) > 0) == (len(gt) > 0))
        pe = [(e["centre"][0], e["centre"][1]) for e in p["eye"]]
        npred += len(pe)
        d = match([tuple(g["centre"]) for g in gt], pe)
        for dd, g in zip(d, gt):
            size = 2 * np.sqrt(g["area"] / np.pi)
            dist.append(dd)
            ratio.append(dd / size)
            within.append(dd <= size)
        fp += max(0, len(pe) - len(gt))
    dist, ratio = np.array(dist), np.array(ratio)
    fin = np.isfinite(dist)
    md = ["# 目の位置を予測するネットワーク（eye_zoom_train/eye_pred、2026-12-22）", "",
          f"入力は保存済みの CLIP の特徴（1024×14×14）。学習画像 3,000 枚のうち 2,700 枚で学習し、300 枚で epoch（{meta['best_epoch']}）と"
          f"2 つ目の目のしきい値（{meta['tau']}）を選んだ。評価は opt120（120 枚）。距離は 512 px、目の大きさは面積と同じ円の直径。", "",
          "## 予測の精度（opt120）", "", "| 指標 | 値 |", "|---|---|",
          f"| 目のあるなしの正解率 | {np.mean(acc):.3f}（{int(np.sum(acc))}/{len(acc)}） |",
          f"| SAM 3 の目（大きい 2 つ）の数 | {len(dist)} |",
          f"| 予測がない目 | {int((~fin).sum())} |",
          f"| 距離の中央値 | {np.median(dist[fin]):.1f} px |",
          f"| 距離の平均 | {dist[fin].mean():.1f} px |",
          f"| 距離 ÷ 目の大きさ（中央値） | {np.median(ratio[fin]):.2f} |",
          f"| 目の大きさ以内に入った割合 | {np.mean(within):.3f} |",
          f"| 余分な予測（正解より多い分） | {fp}（予測の総数 {npred}） |", ""]
    raw = list(csv.DictReader((BASE / "scores.csv").open()))
    pr = [dict(r, cond="pred|eye2") for r in csv.DictReader((EP / "scores.csv").open())]
    allr = [r for r in raw + pr if r["sample"] in with_eyes]
    md += ["## Z 10K を予測した中心で目 ×2 で生成", "", "| 中心 | 再現率 | 保持率 | R_elem | F4 |", "|---|---|---|---|---|"]
    for key, label in (("Z10000|x1", "（×1）"), ("Z10000|eye2", "SAM 3"), ("pred|eye2", "予測")):
        sel = [r for r in allr if r["cond"] == key]
        e = ez.summary_of(sel, tr)
        md.append(f"| {label} | {np.mean([num(r['eyes']) for r in sel if not np.isnan(num(r['eyes']))]):.3f} | "
                  f"{e['eyes']:.2f} | {e['R_elem_4']:.3f} | {e['F4']:.3f} |")
    md += ["", "| 差 | 再現率 | 保持率 | R_elem |", "|---|---|---|---|"]
    for a, b, label in (("pred|eye2", "Z10000|eye2", "予測 − SAM 3"), ("pred|eye2", "Z10000|x1", "予測 − ×1")):
        d = diffs(allr, a, b, "eyes")
        q = diffs(allr, a, b, "eyes", teacher)
        e = diffs(allr, a, b, "R_elem_4")
        md.append(f"| {label} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}] | "
                  f"{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}] |")
    md += ["", f"件数：再現率・保持率 {d[3]}、R_elem {e[3]}（画像×n）。", ""]
    (EP / "report_tables.md").write_text("\n".join(md) + "\n")
    log("report written")


def main():
    cmd = sys.argv[1]
    if cmd in ("train", "eval", "eyenet", "eyegen"):
        name, uuid = sys.argv[2], sys.argv[sys.argv.index("--gpu") + 1]
        fn = {"train": train, "eval": evaljob, "eyenet": lambda _n, u: eyenet(u), "eyegen": eyegen}[cmd]
        return fn(name, uuid)
    return {"sched": sched, "score": score, "report": report}[cmd]()


if __name__ == "__main__":
    sys.exit(main())
