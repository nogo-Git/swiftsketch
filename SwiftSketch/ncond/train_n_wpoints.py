"""ncond/train_n.py with L_points weighted per control point.

L_points (the L1 of the control points, coefficient l1_points_weight as before) becomes
mean(w * |output - target|) over the batch, the strokes and the 8 coordinates (both coordinates
of a control point get its weight). The weights (tools/points_weight.py weights()):
    stroke   a stroke (cubic Bezier) of the teacher with at least FRAC of its 16 points (equally
             spaced along the curve, ends included) within D px of an element contour: 1 + alpha
             on all its 4 control points; 1 otherwise
    point    a control point of the teacher within D px of an element contour: 1 + alpha; 1 otherwise
With --points_norm 1 the weights of each sample are divided by their mean (mean 1 per sample, so
per batch too): the size of L_points stays, only its share between the strokes changes.
The contours are those of tools/points_weight.py (the union per image,
outputs/points_weight/contours_<NAME>.npz, the 512 frame of the teacher SVG); the positions are
the teacher's final control points (the sample's own points, after the stroke sorting of the data
set, back in the 512 frame). With alpha 0 the loss is that of train_n.py. L_raster (LPIPS) and
everything else are unchanged.

Options (on top of those of ncond/train_n.py):
    --points_contours NAME   outputs/points_weight/contours_NAME.npz (required when alpha > 0)
    --points_d D             px in the 512 frame (default 4)
    --points_alpha A         default 0 (the loss of train_n.py)
    --points_mode M          stroke (default) or point
    --points_frac F          the stroke mode's share of the curve points (default 0.5)
    --points_norm 0|1        the mean of the weights 1 per sample (default 1)
They are kept in SAVE_DIR/wpoints.json; a resume with other values stops.

The batch's samples are known from the batch sampler (DataLoader without workers: the batch
just drawn is the one returned); each step checks that the targets are the points of those
samples.

Usage (from SwiftSketch/): as ncond/train_n.py, python -m ncond.train_n_wpoints ... \
    --points_contours v2_3000_final --points_d 4 --points_alpha 3
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import points_weight as pw  # noqa: E402

from ncond import train_n as base  # noqa: E402
from ncond.data_n import BucketBatchSampler, create_data_set, describe  # noqa: E402
from ncond.model_n import create_model  # noqa: E402
from utils import dist_util  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402
from utils.model_util import create_gaussian_diffusion  # noqa: E402
from diffusion import logger  # noqa: E402


def split_args(argv):
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--points_contours", default="")
    parser.add_argument("--points_d", type=float, default=4.0)
    parser.add_argument("--points_alpha", type=float, default=0.0)
    parser.add_argument("--points_mode", choices=["stroke", "point"], default="stroke")
    parser.add_argument("--points_frac", type=float, default=0.5)
    parser.add_argument("--points_norm", type=int, choices=[0, 1], default=1)
    mine, rest = parser.parse_known_args(argv)
    if mine.points_alpha and not mine.points_contours:
        parser.error("--points_alpha > 0 needs --points_contours")
    return mine, rest


class WeightedL1(torch.nn.Module):
    """L1_points of diffusion/Loss_computation.py, mean(w * |a - b|); w None: mean(|a - b|)"""

    def __init__(self):
        super().__init__()
        self.w = None

    def forward(self, control_points, svg_control_points):
        diff = (control_points - svg_control_points).abs()
        return diff.mean() if self.w is None else (diff * self.w).mean()


class RecordingSampler:
    """the batch sampler, with the indices of the batch drawn last"""

    def __init__(self, inner):
        self.inner, self.current = inner, None

    def set_epoch(self, epoch):
        self.inner.set_epoch(epoch)

    def __iter__(self):
        for batch in self.inner:
            self.current = batch
            yield batch

    def __len__(self):
        return len(self.inner)


def sample_weights(dataset, list_file, contours_name, d, alpha, scaling_factor, mode="stroke", frac=0.5, norm=True):
    """[(n, 8) float tensor] per sample of the data set (norm: divided by its mean)"""
    rows = [line.split() for line in Path(list_file).read_text().splitlines() if line.strip()]
    contours = pw.load_contours(contours_name)
    missing = [f"{c}/{f}" for c, f in rows if f"{c}/{f}" not in contours]
    if missing:
        raise SystemExit(f"{len(missing)} images of the list have no contours in {contours_name}, e.g. {missing[:3]}")
    dists, out = {}, []
    for i, points in enumerate(dataset.points):
        k = dataset.feature_index[i]
        if k not in dists:
            c, f = rows[k]
            dists = {k: pw.distance_map(contours[f"{c}/{f}"])}  # samples of a file are consecutive
        p512 = (points.numpy().astype(np.float64) / scaling_factor + 1) / 2 * pw.SIZE  # (n, 4, 2)
        w = pw.weights(p512, dists[k], d, alpha, mode, frac)  # (n, 4)
        if norm:
            w = w / w.mean()
        out.append(torch.tensor(np.repeat(w, 2, axis=1), dtype=torch.float32))  # (n, 8): x and y of each point
    return out


class TrainLoopW(base.TrainLoopN):
    def __init__(self, args, model, diffusion, data, sampler, dataset, weights):
        self.points_of, self.weights = dataset.points, weights
        super().__init__(args, model, diffusion, data, sampler)
        self.l1 = WeightedL1()
        if "L1_points" in diffusion.loss_func.loss_mapper:
            diffusion.loss_func.loss_mapper["L1_points"] = self.l1

    def forward_backward(self, target_rendered_images, target_control_points, image_features, step, resume_step):
        idx = self.sampler.current
        expected = torch.stack([self.points_of[i] for i in idx])
        if not torch.equal(expected, target_control_points.detach().cpu()):
            raise SystemExit("the batch is not the samples drawn by the sampler")
        w = torch.stack([self.weights[i] for i in idx]).to(target_control_points.device) if self.weights else None
        self.mp_trainer.zero_grad()
        bs = target_rendered_images.shape[0]
        micro = self.args.micro_batch or bs
        for start in range(0, bs, micro):
            part = slice(start, min(start + micro, bs))
            size = part.stop - part.start
            self.l1.w = None if w is None else w[part]
            t, weights = self.schedule_sampler.sample(size, dist_util.dev())
            losses = self.diffusion.training_losses(self.model, target_control_points[part],
                                                    target_rendered_images[part], image_features[part],
                                                    t, step, resume_step)
            loss = (losses["loss"] * weights).mean() * size / bs
            base.log_loss_dict(self.diffusion, t, {k: v * weights for k, v in losses.items()})
            self.mp_trainer.backward(loss)
        self.l1.w = None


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
    wpath = Path(args.save_dir) / "wpoints.json"
    if wpath.exists() and json.loads(wpath.read_text()) != vars(mine):
        raise SystemExit(f"{wpath}: resume with other weights {json.loads(wpath.read_text())} vs {vars(mine)}")
    wpath.write_text(json.dumps(vars(mine), indent=2))
    dist_util.setup_dist(args.device)
    logger.configure(dir=args.save_dir, format_strs=["stdout"])

    dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                              args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                              args.cache_path_dir or args.save_dir, args.data_name)
    print(f"samples per n {describe(dataset)}", flush=True)
    weights = []
    if mine.points_alpha:
        weights = sample_weights(dataset, args.list, mine.points_contours, mine.points_d, mine.points_alpha,
                                 args.scaling_factor, mine.points_mode, mine.points_frac, bool(mine.points_norm))
        mixed = sum(bool((w != w.flatten()[0]).any()) for w in weights) / len(weights)
        mean = float(torch.cat([w.flatten() for w in weights]).mean())
        print(f"weighted L_points: mode {mine.points_mode}, d {mine.points_d} px, frac {mine.points_frac}, "
              f"alpha {mine.points_alpha}, norm {mine.points_norm}: {mixed:.1%} of the samples with unequal weights, "
              f"mean weight {mean:.4f}", flush=True)
    sampler = RecordingSampler(BucketBatchSampler(dataset.n, args.batch_size, args.seed))
    data = DataLoader(dataset, batch_sampler=sampler, pin_memory=True)

    model = create_model(args)
    diffusion = create_gaussian_diffusion(args)
    model.to(dist_util.dev())
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    TrainLoopW(args, model, diffusion, data, sampler, dataset, weights).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
