"""Before training, the n-conditioned model must sample exactly as the public model.

On the first --count images of a list (npz with image features), with the public
checkpoint and args.json, classifier-free guidance 2.5 and the same seed:

    A   the official SwiftSketch (utils/model_util.py, load_model_wo_clip), n = 32
    A'  A again (the run-to-run difference of the GPU)
    B   SwiftSketchN (n_values 16 24 32, ncond/model_n.py load_pretrained), n = 32

and prints max |A - A'| and max |A - B| of the sampled control points, plus the
shapes B gives for n = 16 and 24. Writes nothing.

Usage (from SwiftSketch/):
    CUDA_VISIBLE_DEVICES=<uuid> python -m ncond.check_init --list L --data_root R
"""

import argparse
import json
import sys
from pathlib import Path

import torch

import utils.sketch_utils as sketch_utils
from model.cfg_sampler import ClassifierFreeSampleModel
from ncond.model_n import SwiftSketchN, load_pretrained
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_model_and_diffusion, get_model_args, load_model_wo_clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--checkpoint", default="save/sketch-diffusion/model000450000.pt")
    parser.add_argument("--guidance", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=0)
    opts = parser.parse_args()
    args = argparse.Namespace(**json.loads((Path(opts.checkpoint).parent / "args.json").read_text()))
    args.device = 0
    dist_util.setup_dist(0)
    device = dist_util.dev()

    rows = [line.split() for line in Path(opts.list).read_text().splitlines()][:opts.count]
    features = torch.stack([sketch_utils.load_entry(str(Path(opts.data_root) / c / f))["CLIPMiddle_layer4_features"]
                            for c, f in rows]).to(device)
    scale = torch.ones(len(rows), device=device) * opts.guidance

    official, diffusion = create_model_and_diffusion(args)
    load_model_wo_clip(official, torch.load(opts.checkpoint, map_location="cpu"))
    conditioned = SwiftSketchN((16, 24, 32), **get_model_args(args))
    print("new parameters:", load_pretrained(conditioned, opts.checkpoint))

    def sample(model, n):
        fixseed(opts.seed)
        wrapped = ClassifierFreeSampleModel(model).to(device).eval()
        return diffusion.p_sample_loop(wrapped, (len(rows), n, 4, 2), noise=None, clip_denoised=False,
                                       image_features=features, scale=scale, progress=False)

    a = sample(official, 32)
    a2 = sample(official, 32)
    b = sample(conditioned, 32)
    print(f"images {len(rows)}, guidance {opts.guidance}, seed {opts.seed}")
    print(f"max |A - A'| (official twice)       = {(a - a2).abs().max().item():.3e}")
    print(f"max |A - B|  (official vs n-model)  = {(a - b).abs().max().item():.3e}")
    print(f"identical A == B: {torch.equal(a, b)}")
    for n in (16, 24):
        print(f"n-model n = {n}: shape {tuple(sample(conditioned, n).shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
