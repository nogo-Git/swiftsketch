"""ncond/train_refine_n.py with a CLIP term added to the loss of the refinement network.

    L = LPIPS term (as train_refine_n.py: lpips_weight * LPIPS, the public 0.2)
        + clip_lambda * mean over the augmentations of (1 - cos(CLIP(aug(R(S_hat))), e))

R(S_hat) is the refined sketch rendered as for LPIPS (diffvg, 224 px, the same tensor); CLIP is the
OpenAI ViT-B/32 (not the ViT-L/14 of the evaluation), frozen, in float32; the gradient flows back
through the image to the control points. Before CLIP the rendering gets --clip_augs (4) random
augmentations as CLIPasso / the LPIPS of this loss (RandomPerspective(fill 1, p 1, distortion 0.5),
then RandomResizedCrop(224, scale 0.8, ratio 1)), each drawn once for the micro-batch, and the
CLIP normalization. The target e of a sample (unit norm):
    text    the text feature of "a sketch of a {class}"
    image   the image feature of the input photo of the npz (CLIP's own preprocessing)
computed once per image of the list at the start (kept in SAVE_DIR/clip_targets.pt).
With clip_lambda 0 the CLIP term is not computed and the loss is that of train_refine_n.py.

Options (on top of those of ncond/train_refine_n.py):
    --clip_target text|image   (required)
    --clip_lambda L            default 0
    --clip_model NAME          default ViT-B/32
    --clip_augs K              default 4
kept in SAVE_DIR/clip.json; a resume with other values stops. The loss log (loss.csv) gets the
columns CLIP (the weighted term) and CLIP_raw (the mean of 1 - cos).

The batch's samples are known from the batch sampler (ncond/train_n_wpoints.RecordingSampler);
each step checks that the targets are the points of those samples.

Usage (from SwiftSketch/): as ncond/train_refine_n.py, plus --clip_target text --clip_lambda L
"""

import io
import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from diffusion import logger
from ncond import train_n
from ncond import train_refine_n as rbase
from ncond.data_n import BucketBatchSampler, create_data_set, describe
from ncond.model_n import create_model
from ncond.train_n_wpoints import RecordingSampler
from refine_model.train_refine.training_loop_refine_model import log_loss_dict
from utils import dist_util
from utils.fixseed import fixseed
from utils.sketch_utils import rander_image_from_points

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROMPT = "a sketch of a {}"
LOGGED = ("loss", "LPIPS", "L1_points", "CLIP", "CLIP_raw")


def split_args(argv):
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--clip_target", choices=["text", "image"], required=True)
    parser.add_argument("--clip_lambda", type=float, default=0.0)
    parser.add_argument("--clip_model", default="ViT-B/32")
    parser.add_argument("--clip_augs", type=int, default=4)
    return parser.parse_known_args(argv)


class ClipTerm(torch.nn.Module):
    """mean over K augmentations of (1 - cos(CLIP(aug(x)), e)) per sample; x (b, 3, 224, 224) in [0, 1]"""

    def __init__(self, name, augs, device):
        super().__init__()
        import clip

        self.model, self.preprocess = clip.load(name, device=device, jit=False)
        self.model = self.model.float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.augs = augs
        self.augment = transforms.Compose([transforms.RandomPerspective(fill=1, p=1.0, distortion_scale=0.5),
                                           transforms.RandomResizedCrop(224, scale=(0.8, 0.8), ratio=(1.0, 1.0))])
        self.normalize = transforms.Normalize(CLIP_MEAN, CLIP_STD)

    @torch.no_grad()
    def text_targets(self, classes):
        import clip

        tokens = clip.tokenize([PROMPT.format(c) for c in classes]).to(next(self.model.parameters()).device)
        e = self.model.encode_text(tokens).float()
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def image_targets(self, images):
        """images: PIL images"""
        x = torch.stack([self.preprocess(im) for im in images]).to(next(self.model.parameters()).device)
        e = self.model.encode_image(x).float()
        return e / e.norm(dim=-1, keepdim=True)

    def forward(self, x, e, augment=True):
        views = [self.augment(x) for _ in range(self.augs)] if augment else [x]
        feats = self.model.encode_image(self.normalize(torch.cat(views, 0))).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        cos = (feats.reshape(len(views), x.shape[0], -1) * e[None]).sum(-1)  # (K, b)
        return (1 - cos).mean(0)  # (b,)


def targets(clip_term, kind, list_file, data_root, device, batch=64):
    """(images of the list, D) unit vectors"""
    from PIL import Image

    rows = [line.split() for line in Path(list_file).read_text().splitlines() if line.strip()]
    if kind == "text":
        classes = sorted({c for c, _ in rows})
        by_class = dict(zip(classes, clip_term.text_targets(classes)))
        return torch.stack([by_class[c] for c, _ in rows])
    out = []
    for start in range(0, len(rows), batch):
        ims = []
        for c, f in rows[start:start + batch]:
            with np.load(Path(data_root) / c / f, allow_pickle=True) as z:
                ims.append(Image.open(io.BytesIO(z["image"].item())).convert("RGB"))
        out.append(clip_term.image_targets(ims))
    return torch.cat(out)


def render(points, args):
    """normalized points (b, n, 4, 2) -> (b, 3, H, W) as RefineLoop.training_losses renders them"""
    p = (points / args.scaling_factor + 1) / 2 * args.canvas_width
    images, _ = rander_image_from_points(p, args.canvas_width, args.canvas_height)
    return images.permute(0, 3, 1, 2).to(points.device)


def clip_training_losses(loop, model, target_control_points, diffusion_control_points, target_rendered_images,
                         image_features, t, e=None, mode="train"):
    """RefineLoop.training_losses (no logging branch), plus the CLIP term when loop.clip_lambda > 0;
    loop: .args, .loss_func, .clip_lambda, .clip_term"""
    args = loop.args
    model_output = model(x=diffusion_control_points, timesteps=t, image_features=image_features)
    target = target_control_points
    assert model_output.shape == target.shape
    if args.lpips_weight:
        rendered = render(model_output, args)
    else:
        rendered = torch.tensor([0.0]).to(target.device)
    bs, nstrokes, ncp, nfeats = model_output.shape
    terms = loop.loss_func(rendered, target_rendered_images.detach(), model_output.reshape(bs, nstrokes, ncp * nfeats),
                           target.reshape(bs, nstrokes, ncp * nfeats).detach(), mode=mode)
    terms["loss"] = sum(list(terms.values()))
    if loop.clip_lambda:
        if not args.lpips_weight:
            rendered = render(model_output, args)
        raw = loop.clip_term(rendered, e).mean()
        terms["CLIP"] = loop.clip_lambda * raw
        terms["loss"] = terms["loss"] + terms["CLIP"]
        terms["CLIP_raw"] = raw.detach()
    return terms


class RefineLoopClip(rbase.RefineLoopN):
    def __init__(self, args, model, data, sampler, dataset, clip_args, e):
        self.points_of, self.dataset = dataset.base.points, dataset
        self.clip_lambda = clip_args.clip_lambda
        self.e = e
        super().__init__(args, model, data, sampler)
        self.clip_term = ClipTerm(clip_args.clip_model, clip_args.clip_augs, dist_util.dev()) if self.clip_lambda else None

    def forward_backward(self, images, points, diffusion_points, features, step, resume_step):
        idx = self.sampler.current
        expected = torch.stack([self.points_of[i] for i in idx])
        if not torch.equal(expected, points.detach().cpu()):
            raise SystemExit("the batch is not the samples drawn by the sampler")
        e = self.e[[self.dataset.base.feature_index[i] for i in idx]].to(images.device) if self.e is not None else None
        self.mp_trainer.zero_grad()
        bs = images.shape[0]
        micro = self.args.micro_batch or bs
        for start in range(0, bs, micro):
            part = slice(start, min(start + micro, bs))
            size = part.stop - part.start
            t = torch.zeros(size, dtype=torch.long, device=dist_util.dev())
            losses = clip_training_losses(self, self.model, points[part], diffusion_points[part], images[part],
                                          features[part], t, None if e is None else e[part])
            log_loss_dict(losses)
            self.mp_trainer.backward(losses["loss"].mean() * size / bs)

    def run_loop(self):  # train_refine_n.RefineLoopN.run_loop, logging the CLIP columns too
        total = self.resume_step
        batches_per_epoch = len(self.data)
        window, started = [], time.time()
        while total < self.args.num_steps:
            self.sampler.set_epoch(total // batches_per_epoch)
            for points, images, diffusion_points, features in self.data:
                if total >= self.args.num_steps:
                    break
                images = images.permute(0, 3, 1, 2).to(self.device)
                self.run_step(images, points.to(self.device), diffusion_points.to(self.device),
                              features.to(self.device), step=self.step, resume_step=self.resume_step)
                current = logger.get_current()
                window.append({"n": points.shape[1], **{k: float(v) for k, v in current.name2val.items() if k in LOGGED}})
                current.name2val.clear()
                current.name2cnt.clear()
                self.step += 1
                total = self.step + self.resume_step
                if total % self.args.loss_every == 0:
                    row = {"step": total, "seconds": round(time.time() - started, 1),
                           "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
                    for k in window[0]:
                        if k != "n" and k not in row:
                            row[k] = sum(w[k] for w in window) / len(window)
                    row["n_counts"] = "|".join(f"{n}:{sum(w['n'] == n for w in window)}"
                                               for n in sorted({w["n"] for w in window}))
                    self.flush_losses([row])
                    extra = f" LPIPS {row['LPIPS']:.5f} CLIP {row['CLIP']:.5f} raw {row['CLIP_raw']:.4f}" if "CLIP" in row else ""
                    print(f"step {total} loss {row['loss']:.5f}{extra} ({row['seconds']} s)", flush=True)
                    window = []
                if total % self.save_interval == 0:
                    self.save()
                if total % self.args.yield_every == 0:
                    reason = self.should_yield()
                    if reason:
                        if total % self.save_interval:
                            self.save()
                        print(f"YIELD at step {total}: {reason}", flush=True)
                        sys.exit(train_n.YIELD_EXIT)
        if not Path(self.save_dir, f"model{total:09d}.pt").exists():
            self.save()
        print(f"DONE step {total}", flush=True)


def main():
    mine, rest = split_args(sys.argv[1:])
    pre = ArgumentParser(add_help=False)
    pre.add_argument("--points", required=True)
    known, rest = pre.parse_known_args(rest)
    if not any(a == "--base_args" or a.startswith("--base_args=") for a in rest):
        rest += ["--base_args", "save/refinement-network/args.json"]
    sys.argv = [sys.argv[0]] + rest
    args = train_n.parse()
    args.points = known.points
    fixseed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    args_path = Path(args.save_dir) / "args.json"
    if not args_path.exists():
        args_path.write_text(json.dumps(vars(args), indent=4, sort_keys=True))
    else:
        saved = json.loads(args_path.read_text())
        changed = {k for k in vars(args) if k not in ("num_steps", "micro_batch") and saved.get(k) != vars(args)[k]}
        if changed:
            raise SystemExit(f"{args_path}: resume with other arguments {sorted(changed)}")
    cpath = Path(args.save_dir) / "clip.json"
    if cpath.exists() and json.loads(cpath.read_text()) != vars(mine):
        raise SystemExit(f"{cpath}: resume with other CLIP settings {json.loads(cpath.read_text())} vs {vars(mine)}")
    cpath.write_text(json.dumps(vars(mine), indent=2))
    dist_util.setup_dist(args.device)
    logger.configure(dir=args.save_dir, format_strs=["stdout"])

    base = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                           args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                           args.cache_path_dir or args.save_dir, args.data_name)
    dataset = rbase.RefineDataset(base, torch.load(args.points)["points"])
    print(f"samples per n {describe(base)}", flush=True)
    e = None
    if mine.clip_lambda:
        tpath = Path(args.save_dir) / "clip_targets.pt"
        if tpath.exists():
            e = torch.load(tpath)["e"]
        else:
            e = targets(ClipTerm(mine.clip_model, 1, dist_util.dev()), mine.clip_target, args.list, args.data_root,
                        dist_util.dev()).cpu()
            torch.save({"e": e, "settings": vars(mine), "list": args.list}, tpath)
        print(f"CLIP {mine.clip_model} target {mine.clip_target}: {tuple(e.shape)}, lambda {mine.clip_lambda}, "
              f"{mine.clip_augs} augmentations", flush=True)
    sampler = RecordingSampler(BucketBatchSampler(dataset.n, args.batch_size, args.seed))
    data = DataLoader(dataset, batch_sampler=sampler, pin_memory=True)
    model = create_model(args)
    model.to(dist_util.dev())
    RefineLoopClip(args, model, data, sampler, dataset, mine, e).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
