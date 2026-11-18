"""Checks of the CLIP term of the refinement training (SwiftSketch/ncond/train_refine_clip.py), CPU only.

The data, the diffusion outputs and the arguments are those of the refinement training of (iii) 500
(outputs/swiftsketch_runs_3000/cond_iii: diffusion/data.pt, refine/diffusion_points.pt,
refine/args.json); the model starts from the public refinement network as that training does.

    check      1. clip_lambda 0: the loss and the gradient of every parameter equal those of the
                  refinement training (RefineLoop.training_losses), one batch of 32 (the first of the
                  sampler), the same random draws
               2. the CLIP term's gradient reaches the control points through the rasterization
                  (non-zero, finite, on every sample) and the parameters; a small step against it
                  lowers the term (no augmentation, text and image)
               3. 6 images (the first of each class) x n 16 / 24 / 32: 1 - cos of the teacher and of
                  the (iii) 500 output (its diffusion output refined by its refinement network), text
                  and image, without and with the 4 augmentations (the same draws for both)
               -> OUT/check.json, OUT/check.md
    lambda     the first 100 batches of the training (seed 20, epoch 0), 4 samples of each (400): the
               LPIPS term (0.2 x LPIPS, train mode) and 1 - cos (4 augmentations) of the initial model
               (the public refinement network); lambda = 0.3 x mean LPIPS term / mean (1 - cos), per
               target -> OUT/lambda.json (read by tools/swiftsketch_pipeline_clip.py)

OUT = outputs/refine_clip.
Usage: python tools/refine_clip_check.py check | lambda
"""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
SS = REPO / "SwiftSketch"
sys.path.insert(0, str(SS))
os.chdir(SS)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from diffusion.Loss_computation import Loss  # noqa: E402
from ncond import train_refine_clip as rc  # noqa: E402
from ncond import train_refine_n as rbase  # noqa: E402
from ncond.data_n import BucketBatchSampler, create_data_set  # noqa: E402
from ncond.model_n import create_model, load_pretrained  # noqa: E402
from refine_model.train_refine.training_loop_refine_model import TrainLoop as RefineLoop  # noqa: E402

RUN = REPO / "outputs/swiftsketch_runs_3000/cond_iii"
OUT = REPO / "outputs/refine_clip"
RATIO = 0.3
SEED = 1234


def setup():
    args = Namespace(**json.loads((RUN / "refine/args.json").read_text()))
    args.device = "cpu"
    base = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                           args.canvas_height, "cpu", args.scaling_factor, args.sort_by, args.cache_path_dir,
                           args.data_name)
    dataset = rbase.RefineDataset(base, torch.load(args.points)["points"])
    return args, dataset


def model_from(args, path):
    model = create_model(args)
    load_pretrained(model, str(path))
    return model.train()


def batch_of(dataset, idx):
    items = [dataset[i] for i in idx]
    points, images, dpoints, feats = (torch.stack([it[k] for it in items]) for k in range(4))
    return points, images.permute(0, 3, 1, 2), dpoints, feats


def loop_ns(args, lam, clip_term=None):
    return Namespace(args=args, loss_func=Loss(args), clip_lambda=lam, clip_term=clip_term)


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    args, dataset = setup()
    rows = [line.split() for line in Path(args.list).read_text().splitlines() if line.strip()]
    sampler = BucketBatchSampler(dataset.n, args.batch_size, args.seed)
    first = next(iter(sampler))
    points, images, dpoints, feats = batch_of(dataset, first)
    t = torch.zeros(len(first), dtype=torch.long)
    res = {"batch": {"samples": len(first), "n": int(points.shape[1])}}

    # 1. lambda 0 == the refinement training
    model = model_from(args, args.init_checkpoint)
    ns = loop_ns(args, 0.0)
    out = {}
    for name, fn in (("original", lambda: RefineLoop.training_losses(ns, model, points, dpoints, images, feats, t, 0, 0)),
                     ("original_again", lambda: RefineLoop.training_losses(ns, model, points, dpoints, images, feats, t, 0, 0)),
                     ("clip_lambda0", lambda: rc.clip_training_losses(ns, model, points, dpoints, images, feats, t))):
        torch.manual_seed(SEED)
        model.zero_grad()
        terms = fn()
        terms["loss"].mean().backward()
        out[name] = ({k: float(v.mean()) for k, v in terms.items()},
                     {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    (la, ga), (lb, gb), (l2, g2) = out["original"], out["clip_lambda0"], out["original_again"]

    def gdiff(x, y):  # the largest |difference| relative to the largest |gradient| of the parameter
        return max(float((x[k] - y[k]).abs().max() / x[k].abs().max().clamp_min(1e-30)) for k in x)

    res["1_lambda0"] = {"original": la, "clip_lambda0": lb, "original_again": l2, "loss_equal": la == lb,
                        "params_with_grad": len(ga), "same_params": ga.keys() == gb.keys() == g2.keys(),
                        "grads_equal": ga.keys() == gb.keys() and all(torch.equal(ga[k], gb[k]) for k in ga),
                        "grads_equal_original_twice": all(torch.equal(ga[k], g2[k]) for k in ga),
                        "grad_rel_diff_lambda0": gdiff(ga, gb), "grad_rel_diff_original_twice": gdiff(ga, g2)}

    # 2. the gradient through the rasterization
    clip_term = rc.ClipTerm("ViT-B/32", 4, "cpu")
    e_text = rc.targets(clip_term, "text", args.list, args.data_root, "cpu")
    sub = first[:8]
    p8, i8, d8, f8 = batch_of(dataset, sub)
    rows_of_sub = [dataset.base.feature_index[i] for i in sub]
    res["2_gradient"] = {}
    for kind in ("text", "image"):
        e = e_text[rows_of_sub] if kind == "text" else image_targets_for(clip_term, args, rows, rows_of_sub)
        model.zero_grad()
        out_pts = model(x=d8, timesteps=torch.zeros(len(sub), dtype=torch.long), image_features=f8)
        leaf = out_pts.detach().requires_grad_(True)
        torch.manual_seed(SEED)
        term = clip_term(rc.render(leaf, args), e).mean()
        term.backward()
        g = leaf.grad
        per_sample = g.abs().flatten(1).sum(1)
        # the parameters: the same term from the model's output
        torch.manual_seed(SEED)
        clip_term(rc.render(out_pts, args), e).mean().backward()
        pnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
        # a step against the gradient (no augmentation): the term goes down
        with torch.no_grad():
            before = float(clip_term(rc.render(leaf, args), e, augment=False).mean())
        leaf2 = leaf.detach().clone().requires_grad_(True)
        clip_term(rc.render(leaf2, args), e, augment=False).mean().backward()
        steps = {}
        for eps in (1e-3, 3e-3, 1e-2):
            with torch.no_grad():
                moved = leaf2 - eps * leaf2.grad / leaf2.grad.abs().max()
                steps[str(eps)] = float(clip_term(rc.render(moved, args), e, augment=False).mean()) - before
        res["2_gradient"][kind] = {"term": float(term), "grad_finite": bool(torch.isfinite(g).all()),
                                   "samples_with_grad": int((per_sample > 0).sum()), "samples": len(sub),
                                   "points_with_grad_share": float((g.abs().sum(-1) > 0).float().mean()),
                                   "grad_abs_mean": float(g.abs().mean()), "param_grad_norm": pnorm,
                                   "no_aug_term": before, "change_after_step": steps}

    # 3. teacher vs (iii) 500 output
    trained = model_from(args, RUN / "refine/model000010000.pt").eval()
    picks = []
    for cls in sorted({c for c, _ in rows}):
        k = next(i for i, (c, _) in enumerate(rows) if c == cls)
        picks += [i for i in range(len(dataset)) if dataset.base.feature_index[i] == k]
    table = []
    for n in sorted({int(dataset.n[i]) for i in picks}):  # one batch per n
        group = [i for i in picks if int(dataset.n[i]) == n]
        p, im, dp, ft = batch_of(dataset, group)
        with torch.no_grad():
            ours = trained(x=dp, timesteps=torch.zeros(len(group), dtype=torch.long), image_features=ft)
        kinds = {"text": e_text[[dataset.base.feature_index[i] for i in group]],
                 "image": image_targets_for(clip_term, args, rows, [dataset.base.feature_index[i] for i in group])}
        with torch.no_grad():
            r_teacher, r_ours, r_diff = rc.render(p, args), rc.render(ours, args), rc.render(dp, args)
            for kind, e in kinds.items():
                for aug in (False, True):
                    vals = {}
                    for name, r in (("teacher", r_teacher), ("iii500", r_ours), ("diffusion", r_diff)):
                        torch.manual_seed(SEED)
                        vals[name] = clip_term(r, e, augment=aug)
                    for j, i in enumerate(group):
                        c, f = rows[dataset.base.feature_index[i]]
                        table.append({"target": kind, "augment": aug, "class": c, "file": f, "n": n,
                                      **{k: float(v[j]) for k, v in vals.items()}})
    table.sort(key=lambda r: (r["target"], r["augment"], r["class"], r["n"]))
    res["3_teacher_vs_iii500"] = table
    (OUT / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_md(res)
    return 0


def image_targets_for(clip_term, args, rows, idx):
    import io

    from PIL import Image

    ims = []
    for k in idx:
        c, f = rows[k]
        with np.load(Path(args.data_root) / c / f, allow_pickle=True) as z:
            ims.append(Image.open(io.BytesIO(z["image"].item())).convert("RGB"))
    return clip_term.image_targets(ims)


def write_md(res):
    r1, r2, t3 = res["1_lambda0"], res["2_gradient"], res["3_teacher_vs_iii500"]
    md = ["# 精製ネットワークの学習に加える CLIP の項：CPU での確認", "",
          "データ・拡散モデルの出力・設定は (iii) 500 の精製の学習と同じ（runs_3000/cond_iii）。CLIP は OpenAI ViT-B/32（固定）。", "",
          "## 1. λ_clip = 0 で従来の精製の学習と一致", "",
          f"最初のバッチ（{res['batch']['samples']} サンプル、n = {res['batch']['n']}）、乱数をそろえて計算。",
          f"- 損失：従来 {r1['original']['loss']:.8f}、λ_clip = 0 {r1['clip_lambda0']['loss']:.8f} → 一致：{'はい' if r1['loss_equal'] else 'いいえ'}",
          f"- 勾配（{r1['params_with_grad']} 個のパラメータ）がすべて完全に一致：{'はい' if r1['grads_equal'] else 'いいえ'}"
          f"（パラメータごとの最大の相対差 {r1['grad_rel_diff_lambda0']:.1e}）",
          f"- 参考：従来の計算を同じ乱数で 2 回したときの勾配の一致：{'はい' if r1['grads_equal_original_twice'] else 'いいえ'}"
          f"（最大の相対差 {r1['grad_rel_diff_original_twice']:.1e}、損失 {r1['original_again']['loss']:.8f}）", "",
          "## 2. CLIP の項の勾配がラスタ化を通って制御点まで届く", "",
          "8 サンプル。制御点の勾配と、モデルのパラメータの勾配。勾配の逆向きに少し動かしたとき（拡張なし）の項の変化。", "",
          "| e | 項 | 勾配が有限 | 勾配のあるサンプル | 勾配のある制御点 | パラメータの勾配のノルム | 動かした後の変化（1e-3 / 3e-3 / 1e-2） |",
          "|---|---|---|---|---|---|---|"]
    for kind, g in r2.items():
        md.append(f"| {kind} | {g['term']:.4f} | {'はい' if g['grad_finite'] else 'いいえ'} | {g['samples_with_grad']}/{g['samples']} | "
                  f"{g['points_with_grad_share']:.1%} | {g['param_grad_norm']:.3e} | "
                  + " / ".join(f"{v:+.5f}" for v in g["change_after_step"].values()) + " |")
    md += ["", "## 3. 教師と (iii) 500 の出力の CLIP の項（1 − cos、小さいほど良い）", "",
           "各クラスの先頭 1 枚 × n = 16 / 24 / 32。拡張なしと 4 通りの拡張（同じ乱数）。参考に拡散モデルの出力（精製の入力）も。", ""]
    for kind in ("text", "image"):
        for aug in (False, True):
            rs = [r for r in t3 if r["target"] == kind and r["augment"] == aug]
            better = sum(r["teacher"] < r["iii500"] for r in rs)
            md += [f"### e = {kind}、{'拡張あり' if aug else '拡張なし'}：教師の方が良いもの {better}/{len(rs)}", "",
                   "| クラス | n | 教師 | (iii) 500 | 拡散の出力 |", "|---|---|---|---|---|"]
            for r in rs:
                md.append(f"| {r['class']} | {r['n']} | {r['teacher']:.4f} | {r['iii500']:.4f} | {r['diffusion']:.4f} |")
            md.append(f"| 平均 | | {np.mean([r['teacher'] for r in rs]):.4f} | {np.mean([r['iii500'] for r in rs]):.4f} | "
                      f"{np.mean([r['diffusion'] for r in rs]):.4f} |")
            md.append("")
    (OUT / "check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    args, dataset = setup()
    rows = [line.split() for line in Path(args.list).read_text().splitlines() if line.strip()]
    sampler = BucketBatchSampler(dataset.n, args.batch_size, args.seed)
    sampler.set_epoch(0)
    batches = [b for _, b in zip(range(100), iter(sampler))]
    model = model_from(args, args.init_checkpoint)
    clip_term = rc.ClipTerm("ViT-B/32", 4, "cpu")
    e_text = rc.targets(clip_term, "text", args.list, args.data_root, "cpu")
    lp, raw = [], {"text": [], "image": []}
    ns = loop_ns(args, 0.0)
    torch.manual_seed(SEED)
    for k, b in enumerate(batches):
        idx = b[:4]
        p, im, dp, ft = batch_of(dataset, idx)
        rows_idx = [dataset.base.feature_index[i] for i in idx]
        with torch.no_grad():
            out = model(x=dp, timesteps=torch.zeros(len(idx), dtype=torch.long), image_features=ft)
            r = rc.render(out, args)
            bs, ns_, ncp, nf = out.shape
            terms = ns.loss_func(r, im, out.reshape(bs, ns_, ncp * nf), p.reshape(bs, ns_, ncp * nf))
            lp.append(float(terms["LPIPS"].mean()))
            raw["text"].append(float(clip_term(r, e_text[rows_idx]).mean()))
            raw["image"].append(float(clip_term(r, image_targets_for(clip_term, args, rows, rows_idx)).mean()))
        if k % 10 == 0:
            print(f"{k + 1}/100 LPIPS term {np.mean(lp):.4f} text {np.mean(raw['text']):.4f} image {np.mean(raw['image']):.4f}",
                  flush=True)
    m = float(np.mean(lp))
    rec = {"batches": len(batches), "samples_per_batch": 4, "model": str(args.init_checkpoint),
           "lpips_weight": args.lpips_weight, "lpips_term_mean": m, "ratio": RATIO,
           "lambda": {k: RATIO * m / float(np.mean(v)) for k, v in raw.items()},
           "clip_raw_mean": {k: float(np.mean(v)) for k, v in raw.items()},
           "clip_raw_sd_over_batches": {k: float(np.std(v)) for k, v in raw.items()},
           "lpips_term_sd_over_batches": float(np.std(lp))}
    (OUT / "lambda.json").write_text(json.dumps(rec, indent=2))
    print(rec)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    sys.exit({"check": check, "lambda": calibrate}[cmd]() if cmd in ("check", "lambda") else SystemExit(__doc__))
