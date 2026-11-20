"""ncond/train_n.py with a contour term on the predicted sketch (the proposal of 11/18).

The predicted sketch S^0 (the model's x0 prediction, model_mean_type start_x) is drawn with the
differentiable rasterizer of L_raster (pydiffvg, as utils.sketch_utils.render_paths: 2 x 2 samples
per pixel) at SIZE x SIZE (512, the frame of the element masks) with a line of WIDTH px (5.0, the
evaluation's w5). Its alpha A becomes the nearness map
    D = 1 - exp(-(G_sigma * A) / tau)
G_sigma a Gaussian blur (SIGMA 2.5 px, zero outside the canvas). tau is set so that for one straight
line of WIDTH px, D = LEVEL (0.98) at REACH (4) px from the line's edge (the evaluation counts a
contour pixel within 4 px of the ink); D falls to ~0.64 at 5.5 px, ~0.29 at 6.5 px, ~0.09 at 7.5 px
beyond the edge. D depends smoothly on the control points through the rasterization.

    --contour_mode comp   L_comp = 1 - sum(D C) / sum(C), C the element contours of R_elem (0 when C is empty)
    --contour_mode dice   L_dice = 1 - 2 sum(D T) / (sum(D) + sum(T)), T = the same map built from U5
                          (outline | C drawn WIDTH px wide), so both sides have the same thickness
    --contour_lambda L    the term added to the loss is L x mean over the samples (0: the loss of train_n.py)
    --contour_targets N   outputs/dice_loss/targets_N.npz (tools/dice_targets.py)
The term is used at every t, as L_raster. L_points (unweighted) and L_raster are unchanged. The options
are kept in SAVE_DIR/contour.json; a resume with other values stops. loss.csv gets the columns
L_contour_raw (the mean of the term before lambda) and L_contour (after).

Usage (from SwiftSketch/): as ncond/train_n.py,
    python -m ncond.train_n_dice ... --contour_mode comp --contour_lambda 0.05 --contour_targets v2_3000_final
"""

import json
import math
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pydiffvg
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ncond import train_n as base
from ncond.data_n import BucketBatchSampler, create_data_set, describe
from ncond.model_n import create_model
from ncond.train_n_wpoints import RecordingSampler
from diffusion import logger
from diffusion.gaussian_diffusion import ModelMeanType
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_gaussian_diffusion

REPO = Path(__file__).resolve().parents[2]
TARGETS = REPO / "outputs/dice_loss"
SIZE = 512
WIDTH = 5.0
SIGMA = 2.5
REACH = 4.0
LEVEL = 0.98


def split_args(argv):
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--contour_mode", choices=["comp", "dice"], default="comp")
    parser.add_argument("--contour_lambda", type=float, default=0.0)
    parser.add_argument("--contour_targets", default="v2_3000_final")
    mine, rest = parser.parse_known_args(argv)
    return mine, rest


def tau_of(sigma=SIGMA, width=WIDTH, reach=REACH, level=LEVEL):
    """tau with D = level at reach px beyond the edge of one straight line of the width (blur of a band)"""
    phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    r = width / 2 + reach
    band = phi((r + width / 2) / sigma) - phi((r - width / 2) / sigma)
    return band / -math.log(1 - level)


TAU = tau_of()


def render_alpha(points, size=SIZE, width=WIDTH):
    """points (n, 4, 2) in the size frame -> alpha (size, size), as render_paths (2 x 2 samples, seed 0); a line
    width px wide (pydiffvg's stroke_width is half the width: render_paths' 1.0 is the 2.0 of the saved SVG)"""
    shapes, groups = [], []
    for i in range(points.shape[0]):
        shapes.append(pydiffvg.Path(num_control_points=torch.tensor([2]), points=points[i],
                                    stroke_width=torch.tensor(width / 2), is_closed=False))
        groups.append(pydiffvg.ShapeGroup(shape_ids=torch.tensor([i]), fill_color=None,
                                          stroke_color=torch.tensor([0.0, 0.0, 0.0, 1.0])))
    scene = pydiffvg.RenderFunction.serialize_scene(size, size, shapes, groups)
    img = pydiffvg.RenderFunction.apply(size, size, 2, 2, 0, None, *scene)
    return img[:, :, 3]


def gaussian_kernel(sigma=SIGMA, device="cpu"):
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def nearness(alpha, sigma=SIGMA, tau=TAU):
    """alpha (b, H, W) -> D (b, H, W) = 1 - exp(-(G_sigma * alpha) / tau)"""
    k = gaussian_kernel(sigma, alpha.device)
    r = (len(k) - 1) // 2
    x = alpha.unsqueeze(1)
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
    x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    return 1 - torch.exp(-x.squeeze(1).clamp(min=0) / tau)


def to_frame(points, scaling_factor, size=SIZE):
    """normalized points (b, n, 8) or (b, n, 4, 2) -> (b, n, 4, 2) in the size frame"""
    p = points.reshape(points.shape[0], points.shape[1], 4, 2)
    return (p / scaling_factor + 1) / 2 * size


def near_map(points, scaling_factor):
    """normalized points (b, n, 8) -> D (b, SIZE, SIZE)"""
    p = to_frame(points, scaling_factor)
    alpha = torch.stack([render_alpha(p[i]) for i in range(p.shape[0])]).to(points.device)
    return nearness(alpha)


def loss_comp(d, c):
    """d (b, H, W), c (b, H, W) 0/1 -> (b,): 1 - sum(d c) / sum(c), 0 for an empty c"""
    total = c.sum((1, 2))
    hit = (d * c).sum((1, 2))
    return torch.where(total > 0, 1 - hit / total.clamp(min=1), torch.zeros_like(total))


def loss_dice(d, t):
    return 1 - 2 * (d * t).sum((1, 2)) / (d.sum((1, 2)) + t.sum((1, 2))).clamp(min=1e-6)


class Targets:
    """C and U5 of tools/dice_targets.py per row of the list; batch() -> (C, T) on the device"""

    def __init__(self, name, list_file):
        z = np.load(TARGETS / f"targets_{name}.npz")
        rows = [line.split() for line in Path(list_file).read_text().splitlines() if line.strip()]
        keys = [f"{c}__{f}" for c, f in rows]
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise SystemExit(f"{len(missing)} images of the list without targets in {name}, e.g. {missing[:3]}")
        self.packed = [z[k] for k in keys]

    def batch(self, rows, device):
        bits = np.stack([np.unpackbits(self.packed[k])[:2 * SIZE * SIZE].reshape(2, SIZE, SIZE) for k in rows])
        x = torch.from_numpy(bits).to(device=device, dtype=torch.float32)
        c, u5 = x[:, 0], x[:, 1]
        return c, nearness(u5)


class ContourLoss(torch.nn.Module):
    """the diffusion's loss_func plus lam x mean of the contour term; set .target (C or T) before a call"""

    def __init__(self, inner, mode, lam, scaling_factor):
        super().__init__()
        self.inner, self.mode, self.lam, self.sf = inner, mode, lam, scaling_factor
        self.target, self.last = None, None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def term(self, output_control_points):
        d = near_map(output_control_points, self.sf)
        return loss_comp(d, self.target) if self.mode == "comp" else loss_dice(d, self.target)

    def forward(self, sketches, targets, output_control_points, target_control_points, mode="train"):
        terms = self.inner(sketches, targets, output_control_points, target_control_points, mode)
        if self.target is not None:
            values = self.term(output_control_points)
            self.last = values.detach()
            terms["L_contour"] = self.lam * values.mean()
        return terms


class TrainLoopD(base.TrainLoopN):
    def __init__(self, args, model, diffusion, data, sampler, dataset, targets, contour):
        self.points_of, self.feature_index, self.targets = dataset.points, dataset.feature_index, targets
        super().__init__(args, model, diffusion, data, sampler)
        self.contour = contour
        self.window = []

    def forward_backward(self, target_rendered_images, target_control_points, image_features, step, resume_step):
        idx = self.sampler.current
        expected = torch.stack([self.points_of[i] for i in idx])
        if not torch.equal(expected, target_control_points.detach().cpu()):
            raise SystemExit("the batch is not the samples drawn by the sampler")
        self.mp_trainer.zero_grad()
        bs = target_rendered_images.shape[0]
        micro = self.args.micro_batch or bs
        for start in range(0, bs, micro):
            part = slice(start, min(start + micro, bs))
            size = part.stop - part.start
            c, t_map = self.targets.batch([self.feature_index[i] for i in idx[part]], target_control_points.device)
            self.contour.target = c if self.contour.mode == "comp" else t_map
            t, weights = self.schedule_sampler.sample(size, dist_util.dev())
            losses = self.diffusion.training_losses(self.model, target_control_points[part],
                                                    target_rendered_images[part], image_features[part],
                                                    t, step, resume_step)
            loss = (losses["loss"] * weights).mean() * size / bs
            base.log_loss_dict(self.diffusion, t, {k: v * weights for k, v in losses.items()})
            self.mp_trainer.backward(loss)
            self.window += self.contour.last.tolist()
        self.contour.target = None

    def flush_losses(self, rows):
        raw = sum(self.window) / len(self.window) if self.window else float("nan")
        self.window = []
        rows = [{**r, "L_contour_raw": raw, "L_contour": self.contour.lam * raw} for r in rows]
        super().flush_losses(rows)


def main():
    mine, rest = split_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + rest
    args = base.parse()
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
    record = {**vars(mine), "size": SIZE, "width": WIDTH, "sigma": SIGMA, "reach": REACH, "level": LEVEL, "tau": TAU}
    cpath = Path(args.save_dir) / "contour.json"
    if cpath.exists() and json.loads(cpath.read_text()) != record:
        raise SystemExit(f"{cpath}: resume with other contour settings {json.loads(cpath.read_text())} vs {record}")
    cpath.write_text(json.dumps(record, indent=2))
    dist_util.setup_dist(args.device)
    logger.configure(dir=args.save_dir, format_strs=["stdout"])

    dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                              args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                              args.cache_path_dir or args.save_dir, args.data_name)
    print(f"samples per n {describe(dataset)}", flush=True)
    targets = Targets(mine.contour_targets, args.list)
    sampler = RecordingSampler(BucketBatchSampler(dataset.n, args.batch_size, args.seed))
    data = DataLoader(dataset, batch_sampler=sampler, pin_memory=True)

    model = create_model(args)
    diffusion = create_gaussian_diffusion(args)
    if diffusion.model_mean_type != ModelMeanType.START_X:
        raise SystemExit(f"the contour term needs the x0 prediction (model_mean_type {diffusion.model_mean_type})")
    contour = ContourLoss(diffusion.loss_func, mine.contour_mode, mine.contour_lambda, args.scaling_factor)
    diffusion.loss_func = contour
    model.to(dist_util.dev())
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    print(f"contour term: mode {mine.contour_mode}, lambda {mine.contour_lambda}, targets {mine.contour_targets}, "
          f"{SIZE} px, width {WIDTH}, sigma {SIGMA}, tau {TAU:.5f} (D = {LEVEL} at {REACH} px from the edge)", flush=True)
    TrainLoopD(args, model, diffusion, data, sampler, dataset, targets, contour).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
