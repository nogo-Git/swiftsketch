"""Checks of the contour terms of SwiftSketch/ncond/train_n_dice.py before the training (one GPU).

The arguments are those of the diffusion training of (iii) 500 / alpha = 1
(outputs/swiftsketch_runs_3000/cond_iii/diffusion/args.json, identical to the alpha = 1 run's but
save_dir; its data cache data.pt); the model starts from the public diffusion model as those runs do.

    check   1. lambda 0: the loss and the gradient of every parameter of one training batch (the first of
               the sampler, 32 samples, micro-batches of 16) equal those of ncond/train_n.py (TrainLoopN), the
               same random draws; the same computation of train_n.py twice gives the GPU's own floor
            2. the gradient of L_comp / L_dice reaches the control points (finite, non-zero per sample) and the
               parameters; a small step of the points against it lowers the term
            3. per t (5 bins of the 50 steps, 64 samples each, the first batches of the sampler): L_comp / L_dice
               (mean, SD, min, max), the norms of the parameter gradient of 0.2 L_raster, L_points and
               lambda x the term, the number of non-finite values; the teachers' terms for reference
            4. lambda: the first 10 batches of the training (320 samples, t as the training draws it):
               lambda = 0.3 x mean(0.2 LPIPS) / mean(term), per mode; the time of one step with and without the
               term
            -> OUT/check.json, OUT/check.md (lambda in OUT/lambda.json)
    figure  D of a few teachers and of the initial model's x0 prediction at t 5 / 25 / 45, with C and T
            -> OUT/figure_D.png

OUT = outputs/dice_loss.
Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/dice_loss_check.py check | figure
"""

import copy
import json
import os
import random
import statistics as st
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SS = REPO / "SwiftSketch"
sys.path.insert(0, str(SS))
os.chdir(SS)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from diffusion import logger  # noqa: E402
from ncond import train_n as base  # noqa: E402
from ncond import train_n_dice as td  # noqa: E402
from ncond.data_n import BucketBatchSampler, create_data_set  # noqa: E402
from ncond.model_n import create_model  # noqa: E402
from ncond.train_n_wpoints import RecordingSampler  # noqa: E402
from utils import dist_util  # noqa: E402
from utils.model_util import create_gaussian_diffusion  # noqa: E402

RUN = REPO / "outputs/swiftsketch_runs_3000/cond_iii/diffusion"
OUT = REPO / "outputs/dice_loss"
RATIO = 0.3
SEED = 1234
MODES = ("comp", "dice")
BINS = [(0, 9), (10, 19), (20, 29), (30, 39), (40, 49)]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class Ctx:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="dice_check_", dir=OUT))
        args = Namespace(**json.loads((RUN / "args.json").read_text()))
        args.save_dir = str(self.tmp)
        args.cache_path_dir = str(RUN)
        args.device = 0 if torch.cuda.is_available() else "cpu"
        self.args = args
        dist_util.setup_dist(args.device)
        logger.configure(dir=str(self.tmp), format_strs=["stdout"])
        self.dev = dist_util.dev()
        self.dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type,
                                       args.canvas_width, args.canvas_height, "cpu", args.scaling_factor,
                                       args.sort_by, args.cache_path_dir, args.data_name)
        self.targets = td.Targets("v2_3000_final", args.list)

    def sampler(self):
        return RecordingSampler(BucketBatchSampler(self.dataset.n, self.args.batch_size, self.args.seed))

    def batches(self, k):
        """the first k batches of epoch 0: [(idx, points, images, features)] on the device"""
        s = self.sampler()
        s.set_epoch(0)
        out = []
        for idx in s:
            items = [self.dataset[i] for i in idx]
            pts = torch.stack([x[0] for x in items]).to(self.dev)
            img = torch.stack([x[1] for x in items]).permute(0, 3, 1, 2).to(self.dev)
            feat = torch.stack([x[2] for x in items]).to(self.dev)
            out.append((idx, pts, img, feat))
            if len(out) == k:
                return out
        return out

    def model(self):
        m = create_model(self.args)
        from ncond.model_n import load_pretrained
        load_pretrained(m, self.args.init_checkpoint)
        return m.to(self.dev)

    def diffusion(self, mode=None, lam=0.0):
        d = create_gaussian_diffusion(self.args)
        if mode:
            d.loss_func = td.ContourLoss(d.loss_func, mode, lam, self.args.scaling_factor)
        return d

    def maps(self, idx, mode):
        c, t = self.targets.batch([self.dataset.feature_index[i] for i in idx], self.dev)
        return c if mode == "comp" else t


def grads(model):
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]


def one_step(ctx, loop_cls, mode, batch, seed):
    """a fresh loop from the public model, forward_backward of the batch -> (logged loss, grads)"""
    args = copy.copy(ctx.args)
    model = ctx.model()
    diffusion = ctx.diffusion(mode, 0.0)
    sampler = ctx.sampler()
    data = DataLoader(ctx.dataset, batch_sampler=sampler)
    if loop_cls is td.TrainLoopD:
        loop = td.TrainLoopD(args, model, diffusion, data, sampler, ctx.dataset, ctx.targets, diffusion.loss_func)
    else:
        loop = base.TrainLoopN(args, model, diffusion, data, sampler)
    idx, pts, img, feat = batch
    sampler.current = idx
    seed_all(seed)
    loop.forward_backward(img, pts, feat, 0, 0)
    cur = logger.get_current()
    vals = {k: float(v) for k, v in cur.name2val.items() if k in ("loss", "LPIPS", "L1_points", "L_contour")}
    cur.name2val.clear()
    cur.name2cnt.clear()
    return vals, grads(model)


def max_diff(ga, gb):
    d = max(float((a - b).abs().max()) for a, b in zip(ga, gb))
    scale = max(float(a.abs().max()) for a in ga)
    return d, d / scale


def check1(ctx):
    batch = ctx.batches(1)[0]
    ref, g_ref = one_step(ctx, base.TrainLoopN, None, batch, SEED)
    ref2, g_ref2 = one_step(ctx, base.TrainLoopN, None, batch, SEED)
    out = {"batch_n": int(batch[1].shape[1]), "samples": len(batch[0]), "train_n": ref, "train_n_again": ref2,
           "floor_grad_maxabs": max_diff(g_ref, g_ref2)[0], "floor_grad_rel": max_diff(g_ref, g_ref2)[1],
           "floor_loss": abs(ref["loss"] - ref2["loss"])}
    for mode in MODES:
        mine, g = one_step(ctx, td.TrainLoopD, mode, batch, SEED)
        a, r = max_diff(g_ref, g)
        out[mode] = {"values": mine, "loss_diff": abs(mine["loss"] - ref["loss"]), "grad_maxabs": a, "grad_rel": r,
                     "L_contour_zero": mine.get("L_contour", 0.0) == 0.0}
    return out


def check2(ctx):
    model = ctx.model()
    diffusion = ctx.diffusion()
    idx, pts, img, feat = ctx.batches(1)[0]
    idx, pts, img, feat = idx[:8], pts[:8], img[:8], feat[:8]
    out = {}
    for mode in MODES:
        target = ctx.maps(idx, mode)
        loss = td.ContourLoss(None, mode, 1.0, ctx.args.scaling_factor)
        loss.target = target
        res = {}
        for t_value in (5, 25, 45):
            t = torch.full((len(idx),), t_value, device=ctx.dev, dtype=torch.long)
            seed_all(SEED)
            x_t = diffusion.q_sample(pts, t, noise=torch.randn_like(pts))
            model.zero_grad()
            pred = diffusion._wrap_model(model)(x=x_t, ts=diffusion._scale_timesteps(t), image_features=feat)
            leaf = pred.detach().clone().requires_grad_(True)
            v = loss.term(leaf.reshape(len(idx), pts.shape[1], 8))
            v.sum().backward()
            g = leaf.grad.reshape(len(idx), -1)
            per = g.norm(dim=1)
            with torch.no_grad():
                after = {}
                for eps in (0.05, 0.5):  # the norm of the move of all points of a sample (normalized units, range +-2)
                    step = leaf - eps * leaf.grad / per.clamp(min=1e-12).view(-1, 1, 1, 1) * (per > 0).view(-1, 1, 1, 1)
                    after[eps] = loss.term(step.reshape(len(idx), pts.shape[1], 8))
            # through the model
            vm = loss.term(pred.reshape(len(idx), pts.shape[1], 8)).mean()
            vm.backward()
            pnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
            res[t_value] = {"term": v.tolist(), "points_grad_norm": per.tolist(),
                            "finite": bool(torch.isfinite(g).all()), "nonzero_samples": int((per > 0).sum()),
                            "after_step": {str(e): x.tolist() for e, x in after.items()},
                            "lowered": {str(e): int((x < v.detach()).sum()) for e, x in after.items()},
                            "param_grad_norm": pnorm}
        out[mode] = res
    return out


def check3(ctx, lam):
    model = ctx.model()
    batches = ctx.batches(4)  # 128 samples: the same 64 for every bin (the first two batches), teachers of all four
    params = [p for p in model.parameters() if p.requires_grad]
    out = {"bins": {}}
    for mode in MODES:
        teacher = []
        for idx, pts, _, _ in batches:
            loss = td.ContourLoss(None, mode, 1.0, ctx.args.scaling_factor)
            with torch.no_grad():
                for k in range(0, len(idx), 16):
                    loss.target = ctx.maps(idx[k:k + 16], mode)
                    teacher += loss.term(pts[k:k + 16].reshape(len(idx[k:k + 16]), pts.shape[1], 8)).tolist()
        out[f"teacher_{mode}"] = {"mean": st.mean(teacher), "sd": st.pstdev(teacher), "samples": len(teacher)}
    for lo, hi in BINS:
        row = {m: [] for m in MODES}
        gn = {k: [] for k in ("LPIPS", "L1_points", *MODES)}
        bad = {m: 0 for m in MODES}
        print(f"check3 bin {lo}-{hi}", flush=True)
        for idx, pts, img, feat in batches[:2]:
            for k in range(0, len(idx), 16):
                sl = slice(k, k + 16)
                sub = idx[sl]
                g = torch.Generator(device="cpu").manual_seed(SEED + lo + k)
                t = torch.randint(lo, hi + 1, (len(sub),), generator=g).to(ctx.dev)
                for mode in MODES:
                    diffusion = ctx.diffusion(mode, 1.0)
                    diffusion.loss_func.target = ctx.maps(sub, mode)
                    seed_all(SEED + lo + k)
                    terms = diffusion.training_losses(model, pts[sl], img[sl], feat[sl], t, 0, 0)
                    vals = diffusion.loss_func.last
                    bad[mode] += int((~torch.isfinite(vals)).sum())
                    row[mode] += vals.tolist()
                    names = [("L_contour", mode)] + ([("LPIPS", "LPIPS"), ("L1_points", "L1_points")] if mode == "comp" else [])
                    for i, (key, label) in enumerate(names):
                        gr = torch.autograd.grad(terms[key], params, retain_graph=i < len(names) - 1, allow_unused=True)
                        norm = float(torch.sqrt(sum((x ** 2).sum() for x in gr if x is not None)))
                        gn[label].append(norm * (lam[mode] if key == "L_contour" else 1.0))
        out["bins"][f"{lo}-{hi}"] = {
            **{m: {"mean": st.mean(row[m]), "sd": st.pstdev(row[m]), "min": min(row[m]), "max": max(row[m]),
                   "nonfinite": bad[m]} for m in MODES},
            "grad_norm": {k: {"mean": st.mean(v), "max": max(v)} for k, v in gn.items()}}
    return out


def check4(ctx):
    model = ctx.model()
    batches = ctx.batches(10)
    lp, terms_ = [], {m: [] for m in MODES}
    from diffusion.resample import create_named_schedule_sampler
    sampler = create_named_schedule_sampler("uniform", ctx.diffusion())
    seed_all(20)
    for b, (idx, pts, img, feat) in enumerate(batches):
        for k in range(0, len(idx), 16):
            sl = slice(k, k + 16)
            t, _ = sampler.sample(len(idx[sl]), ctx.dev)
            noise = torch.randn_like(pts[sl])
            for mode in MODES:
                diffusion = ctx.diffusion(mode, 1.0)
                diffusion.loss_func.target = ctx.maps(idx[sl], mode)
                seed_all(1000 + 100 * b + k)  # the same LPIPS augmentations for both modes
                with torch.no_grad():
                    terms = diffusion.training_losses(model, pts[sl], img[sl], feat[sl], t, 0, 0, noise=noise)
                terms_[mode] += diffusion.loss_func.last.tolist()
                if mode == "comp":
                    lp.append(float(terms["LPIPS"]))
    lpips = st.mean(lp)
    lam = {m: RATIO * lpips / st.mean(terms_[m]) for m in MODES}
    timing = {}
    batch = batches[0]
    for name, mode in (("train_n", None), ("comp", "comp"), ("dice", "dice")):
        model = ctx.model()
        diffusion = ctx.diffusion(mode, lam.get(mode, 0.0))
        sampler = ctx.sampler()
        data = DataLoader(ctx.dataset, batch_sampler=sampler)
        loop = (td.TrainLoopD(ctx.args, model, diffusion, data, sampler, ctx.dataset, ctx.targets, diffusion.loss_func)
                if mode else base.TrainLoopN(ctx.args, model, diffusion, data, sampler))
        sampler.current = batch[0]
        times = []
        for i in range(4):
            torch.cuda.synchronize()
            t0 = time.time()
            loop.run_step(batch[2], batch[1], batch[3], step=i, resume_step=0)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        timing[name] = st.mean(times[1:])
        logger.get_current().name2val.clear()
        logger.get_current().name2cnt.clear()
    return {"batches": len(batches), "samples": len(lp) * 16, "lpips_term_mean": lpips,
            "term_mean": {m: st.mean(v) for m, v in terms_.items()}, "lambda": lam, "ratio": RATIO,
            "seconds_per_step": timing}


def check1_cpu():
    """check 1 on the CPU (CUDA_VISIBLE_DEVICES empty): no atomic adds, so equal means equal"""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (empty)")
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    result = check1(Ctx())
    (OUT / "check1_cpu.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


def check():
    """the checks in order; each result is kept in OUT/check_partial.json, a new start skips those done"""
    import faulthandler
    faulthandler.enable()
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / "check_partial.json"
    result = json.loads(part.read_text()) if part.exists() else {}
    result.update({"tau": td.TAU, "sigma": td.SIGMA, "width": td.WIDTH, "size": td.SIZE, "reach": td.REACH,
                   "level": td.LEVEL, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")})
    ctx = Ctx()
    t0 = time.time()
    for name, fn in (("check1", lambda: check1(ctx)), ("check2", lambda: check2(ctx)), ("check4", lambda: check4(ctx)),
                     ("check3", lambda: check3(ctx, result["check4"]["lambda"]))):
        if name in result:
            continue
        print(f"{name} ...", flush=True)
        result[name] = fn()
        part.write_text(json.dumps(result, indent=1))
        print(f"{name} done ({time.time() - t0:.0f} s)", flush=True)
    result["seconds"] = time.time() - t0
    (OUT / "check.json").write_text(json.dumps(result, indent=1))
    (OUT / "lambda.json").write_text(json.dumps({"lambda": result["check4"]["lambda"], "ratio": RATIO,
                                                 "lpips_term_mean": result["check4"]["lpips_term_mean"],
                                                 "term_mean": result["check4"]["term_mean"],
                                                 "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    write_md(result)
    return 0


def write_md(r):
    c1, c4, c3 = r["check1"], r["check4"], r["check3"]
    md = ["# 輪郭の損失（D1 = L_comp、D2 = L_dice）の学習前の確認", "",
          f"D：予測 Ŝ⁰ を diffvg（L_raster と同じ描画、画素あたり 2 × 2 の標本）で {r['size']} px・太さ {r['width']} px に描き、"
          f"その不透明度をガウス（σ = {r['sigma']} px）でぼかして D = 1 − exp(−ぼかし / τ)、τ = {r['tau']:.5f}"
          f"（まっすぐな線 1 本で、線の縁から {r['reach']} px の所で D = {r['level']}）。", "",
          "## 1. λ = 0 で ncond/train_n.py と一致するか", "",
          f"最初の 1 バッチ（{c1['samples']} 枚、n = {c1['batch_n']}、16 枚ずつ）、同じ乱数。",
          f"train_n.py を 2 回：loss の差 {c1['floor_loss']:.2e}、勾配の差の最大 {c1['floor_grad_maxabs']:.2e}（相対 {c1['floor_grad_rel']:.2e}）＝GPU の揺らぎの目安", ""]
    cpu = json.loads((OUT / "check1_cpu.json").read_text()) if (OUT / "check1_cpu.json").exists() else None
    if cpu:
        md.append(f"CPU（決定的）：train_n.py を 2 回で loss の差 {cpu['floor_loss']:.2e}、勾配の差の最大 {cpu['floor_grad_maxabs']:.2e}")
        for m in MODES:
            x = cpu[m]
            md.append(f"- CPU {m}：loss {x['values']['loss']:.6f}（train_n.py {cpu['train_n']['loss']:.6f}、差 {x['loss_diff']:.2e}）、"
                      f"勾配の差の最大 {x['grad_maxabs']:.2e}（相対 {x['grad_rel']:.2e}）、L_contour = 0：{x['L_contour_zero']}")
        md += ["", "GPU："]
    for m in MODES:
        x = c1[m]
        md.append(f"- {m}：loss {x['values']['loss']:.6f}（train_n.py {c1['train_n']['loss']:.6f}、差 {x['loss_diff']:.2e}）、"
                  f"勾配の差の最大 {x['grad_maxabs']:.2e}（相対 {x['grad_rel']:.2e}）、L_contour = 0：{x['L_contour_zero']}")
    md += ["", "## 2. 勾配が制御点まで届くか（8 枚、t = 5 / 25 / 45）", "",
           "一歩：1 枚の制御点全体を、勾配と逆向きに長さ 0.05 / 0.5 だけ動かす（正規化した座標、範囲 ±2）。",
           "", "| 損失 | t | 項の平均 | 制御点の勾配：有限 / 0 でない枚数 | 勾配の大きさ（平均） | 下がった枚数：0.05 / 0.5 | 重みの勾配の大きさ |",
           "|---|---|---|---|---|---|---|"]
    for m in MODES:
        for t, x in r["check2"][m].items():
            md.append(f"| {m} | {t} | {st.mean(x['term']):.3f} | {x['finite']} / {x['nonzero_samples']} of 8 | "
                      f"{st.mean(x['points_grad_norm']):.3g} | {x['lowered']['0.05']} / {x['lowered']['0.5']} of 8 | {x['param_grad_norm']:.3g} |")
    md += ["", "## 3. 時刻 t ごと（64 枚、各区間）", "",
           f"教師の値（参考、128 枚）：L_comp {c3['teacher_comp']['mean']:.3f} ± {c3['teacher_comp']['sd']:.3f}、"
           f"L_dice {c3['teacher_dice']['mean']:.3f} ± {c3['teacher_dice']['sd']:.3f}", "",
           "| t | L_comp 平均 ± SD [最小, 最大] | L_dice 平均 ± SD [最小, 最大] | 有限でない値 | 重みの勾配の大きさ：0.2 L_raster | L_points | λ L_comp | λ L_dice |",
           "|---|---|---|---|---|---|---|---|"]
    for b, x in c3["bins"].items():
        g = x["grad_norm"]
        md.append(f"| {b} | {x['comp']['mean']:.3f} ± {x['comp']['sd']:.3f} [{x['comp']['min']:.3f}, {x['comp']['max']:.3f}] | "
                  f"{x['dice']['mean']:.3f} ± {x['dice']['sd']:.3f} [{x['dice']['min']:.3f}, {x['dice']['max']:.3f}] | "
                  f"{x['comp']['nonfinite'] + x['dice']['nonfinite']} | {g['LPIPS']['mean']:.3g} | {g['L1_points']['mean']:.3g} | "
                  f"{g['comp']['mean']:.3g}（最大 {g['comp']['max']:.3g}） | {g['dice']['mean']:.3g}（最大 {g['dice']['max']:.3g}） |")
    md += ["", "## 4. λ と時間", "",
           f"学習の最初の {c4['batches']} バッチ（{c4['samples']} 枚、t は学習と同じく一様）、公開モデルから：0.2 L_raster の平均 {c4['lpips_term_mean']:.4f}、"
           f"L_comp の平均 {c4['term_mean']['comp']:.4f}、L_dice の平均 {c4['term_mean']['dice']:.4f}", "",
           f"- λ（D1, L_comp）= {RATIO} × {c4['lpips_term_mean']:.4f} / {c4['term_mean']['comp']:.4f} = **{c4['lambda']['comp']:.4f}**",
           f"- λ（D2, L_dice）= {RATIO} × {c4['lpips_term_mean']:.4f} / {c4['term_mean']['dice']:.4f} = **{c4['lambda']['dice']:.4f}**",
           f"- 1 ステップ（32 枚）の時間：train_n.py {c4['seconds_per_step']['train_n']:.2f} s、D1 {c4['seconds_per_step']['comp']:.2f} s、"
           f"D2 {c4['seconds_per_step']['dice']:.2f} s（{r['gpu']}）"]
    (OUT / "check.md").write_text("\n".join(md) + "\n")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for family in ("Noto Sans CJK JP", "IPAexGothic", "TakaoGothic"):
        from matplotlib import font_manager
        if any(x.name == family for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = family
            break
    ctx = Ctx()
    model = ctx.model()
    diffusion = ctx.diffusion()
    rows = [line.split() for line in Path(ctx.args.list).read_text().splitlines() if line.strip()]
    picks = []
    for cls in ("bird", "cat", "dog", "elephant"):
        k = next(i for i, (c, _) in enumerate(rows) if c == cls)
        i = next(j for j, fi in enumerate(ctx.dataset.feature_index) if fi == k and ctx.dataset.n[j] == 16)
        picks.append((cls, rows[k][1], i))
    cols = ["教師", "D（教師）", "C と D", "T（D2）", "x̂0 t=5", "D t=5", "x̂0 t=45", "D t=45"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.4 * len(cols), 2.5 * len(picks)))
    for r, (cls, f, i) in enumerate(picks):
        pts, _, feat = ctx.dataset[i]
        pts, feat = pts[None].to(ctx.dev), feat[None].to(ctx.dev)
        c, t_map = ctx.targets.batch([ctx.dataset.feature_index[i]], ctx.dev)
        def draw(p):
            a = td.render_alpha(td.to_frame(p, ctx.args.scaling_factor)[0])
            return a, td.nearness(a[None])[0]
        a, d = draw(pts)
        lc = float(td.loss_comp(d[None], c)[0])
        ld = float(td.loss_dice(d[None], t_map)[0])
        cells = [(1 - a, "gray", f"{cls}/{Path(f).stem}"), (d, "magma", f"L_comp {lc:.3f}, L_dice {ld:.3f}")]
        over = torch.stack([d, d, d], -1).clone()
        over[c[0] > 0] = torch.tensor([0.0, 0.8, 1.0], device=ctx.dev)
        cells.append((over, None, "C（水色）"))
        cells.append((t_map[0], "magma", "T"))
        for tv in (5, 45):
            seed_all(SEED)
            t = torch.full((1,), tv, device=ctx.dev, dtype=torch.long)
            with torch.no_grad():
                x_t = diffusion.q_sample(pts, t, noise=torch.randn_like(pts))
                pred = diffusion._wrap_model(model)(x=x_t, ts=diffusion._scale_timesteps(t), image_features=feat)
            a2, d2 = draw(pred)
            lc2 = float(td.loss_comp(d2[None], c)[0])
            cells += [(1 - a2, "gray", f"t={tv}"), (d2, "magma", f"L_comp {lc2:.3f}")]
        for j, (img, cmap, title) in enumerate(cells):
            ax = axes[r, j]
            ax.imshow(img.detach().cpu().numpy(), cmap=cmap, vmin=0, vmax=1)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    for j, name in enumerate(cols):
        axes[0, j].text(0.5, 1.18, name, transform=axes[0, j].transAxes, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figure_D.png", dpi=110)
    print(OUT / "figure_D.png")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in ("check", "check1_cpu", "figure"):
        sys.exit({"check": check, "check1_cpu": check1_cpu, "figure": figure}[sys.argv[1]]())
    raise SystemExit(__doc__)
