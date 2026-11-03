"""Sketches from a (fine-tuned or public) SwiftSketch, for n = 16 / 24 / 32.

    --model P        diffusion checkpoint; its args.json (same directory) gives the model,
                     the diffusion and n_values (no n_values: the official model)
    --refine P       refinement checkpoint (optional; its args.json likewise)
    --cut_from N     sample N strokes (and refine them), then keep the first n (condition
                     (i) and the public model); otherwise n strokes are sampled for n
    --list / --data_root   "class file.npz" lines; the npz must hold the image features

Sampling as generate.py: classifier-free guidance (--guidance 2.5), 50 diffusion steps,
the refinement network at t = 0 on the diffusion output. Per (seed, n) the generator is
seeded with seed * 1000 + n, then the images go in list order in batches of --batch.

Writes OUT/<class>/<sample>/n<n>_s<seed>.svg (224 canvas, as generate.py) and .png (the
SVG rendered at 512 px on white) and OUT/generation.json (settings and seconds per
batch). Skips (seed, n) whose files all exist.

--points_from DATA.pt (instead of --list): the diffusion output for every sample of a
training data cache (ncond/data_n.py, in its order, n from the sample), saved as
normalized points to --points_out (training data of the refinement network).

Usage (from SwiftSketch/): python -m ncond.generate_n --model M [--refine R] --list L
    --data_root D --n 16 24 32 --seeds 0 --out OUT
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import cairosvg
import torch

import utils.sketch_utils as sketch_utils
from model.cfg_sampler import ClassifierFreeSampleModel
from ncond.model_n import create_model, load_pretrained
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_gaussian_diffusion

FEATURES_KEY = "CLIPMiddle_layer4_features"


def load(path):
    args = argparse.Namespace(**json.loads((Path(path).parent / "args.json").read_text()))
    args.device = 0
    args.use_wandb = 0
    model = create_model(args)
    load_pretrained(model, path)
    return args, model.to(dist_util.dev()).eval()


class Sampler:
    def __init__(self, model_path, refine_path, guidance):
        self.args, model = load(model_path)
        self.diffusion = create_gaussian_diffusion(self.args)
        self.guidance = guidance
        self.model = ClassifierFreeSampleModel(model).to(dist_util.dev()).eval() if guidance != 1 else model
        self.refine = load(refine_path)[1] if refine_path else None

    @torch.no_grad()
    def __call__(self, features, n, refine=True):
        bs = features.shape[0]
        scale = torch.ones(bs, device=features.device) * self.guidance if self.guidance != 1 else None
        points = self.diffusion.p_sample_loop(self.model, (bs, n, 4, 2), noise=None, clip_denoised=False,
                                              image_features=features, scale=scale, progress=False)
        if refine and self.refine is not None:
            t = torch.zeros(bs, dtype=torch.long, device=features.device)
            points = self.refine(x=points, timesteps=t, image_features=features)
        return points


def write_sketch(points, args, svg_path):
    pixels = sketch_utils.denormalize_points(points.unsqueeze(0), args.scaling_factor, args.canvas_width)
    _, svgs = sketch_utils.rander_image_from_points(pixels, args.canvas_width, args.canvas_height,
                                                     return_svg_content=True)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svgs[0])
    png = cairosvg.svg2png(bytestring=svgs[0].encode(), output_width=512, output_height=512,
                           background_color="white")
    svg_path.with_suffix(".png").write_bytes(png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--refine", default="")
    parser.add_argument("--guidance", type=float, default=2.5)
    parser.add_argument("--cut_from", type=int, default=0)
    parser.add_argument("--list")
    parser.add_argument("--data_root")
    parser.add_argument("--n", nargs="+", type=int, default=[16, 24, 32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--out")
    parser.add_argument("--points_from")
    parser.add_argument("--points_out")
    parser.add_argument("--points_seed", type=int, default=0)
    opts = parser.parse_args()
    dist_util.setup_dist(0)
    device = dist_util.dev()
    sampler = Sampler(opts.model, opts.refine, opts.guidance)

    if opts.points_from:
        cache = torch.load(opts.points_from)
        out = [None] * len(cache["points"])
        for n in sorted(set(cache["n"])):
            idx = [i for i, m in enumerate(cache["n"]) if m == n]
            fixseed(opts.points_seed * 1000 + n)
            for k in range(0, len(idx), opts.batch):
                part = idx[k:k + opts.batch]
                feats = torch.stack([cache["features"][cache["feature_index"][i]] for i in part]).to(device)
                points = sampler(feats, n, refine=False).cpu()
                for i, p in zip(part, points):
                    out[i] = p
            print(f"points n = {n}: {len(idx)}", flush=True)
        Path(opts.points_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"points": out, "model": opts.model, "guidance": opts.guidance, "seed": opts.points_seed},
                   opts.points_out)
        return 0

    rows = [line.split() for line in Path(opts.list).read_text().splitlines() if line.strip()]
    features = [sketch_utils.load_entry(str(Path(opts.data_root) / c / f))[FEATURES_KEY] for c, f in rows]
    out = Path(opts.out)
    record_path = out / "generation.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"batches": []}
    record.update({"model": opts.model, "refine": opts.refine, "guidance": opts.guidance,
                   "cut_from": opts.cut_from, "list": opts.list, "batch": opts.batch})
    for seed in opts.seeds:
        for n in opts.n:
            targets = [out / c / Path(f).stem / f"n{n}_s{seed}.svg" for c, f in rows]
            if all(t.exists() and t.with_suffix(".png").exists() for t in targets):
                continue
            fixseed(seed * 1000 + n)
            for k in range(0, len(rows), opts.batch):
                feats = torch.stack(features[k:k + opts.batch]).to(device)
                torch.cuda.synchronize()
                start = time.time()
                points = sampler(feats, opts.cut_from or n)
                torch.cuda.synchronize()
                seconds = time.time() - start
                points = points[:, :n].cpu()
                for p, t in zip(points, targets[k:k + opts.batch]):
                    write_sketch(p, sampler.args, t)
                record["batches"].append({"seed": seed, "n": n, "images": len(feats), "seconds": round(seconds, 3)})
            print(f"seed {seed} n {n}: {len(rows)} sketches", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
