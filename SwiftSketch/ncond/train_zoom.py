"""ncond.train_n with the eye zoom of tools/eye_zoom.py applied on the fly (tools/eye_zoom_train.py; the user's request
of 12/21).

Extra options:
    --zoom_prob P        each sample with eyes is zoomed with probability P (0: the control run, the same batches,
                         timesteps and noise: the zoom draws from its own numpy generator, seeded per step)
    --zoom_min S0 --zoom_max S1   the factor ~ U(S0, S1)
    --eyes FILE          tools/eye_zoom_train's train_eyes.json (per image of the list, in its order: the eye
                         components; the image index is the cache's feature_index)
    --masked FILE        masked_3000.npy (uint8, images x 512 x 512 x 3: the masked input images)
A zoomed sample: the 512 masked image warped on the GPU (bilinear, white outside), rounded to uint8, then the CLIP
RN101 layer 3 features as tools/swiftsketch_features.py (CLIPMidlleFeutures(dev, 3), fp16 on the GPU, from a PIL
image); the teacher strokes (the cache's normalized points) moved forward with eye_zoom_v2.forward_fit (64 points
per stroke, a cubic fit) on the 512 frame; the target image rendered again from them (diffvg, as the cache).
Zoom counts per step go to SAVE_DIR/zoom.csv every --loss_every steps.
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ncond import train_n
from ncond.data_n import BucketBatchSampler, create_data_set, describe
from ncond.model_n import create_model
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_gaussian_diffusion

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import eye_zoom as ez  # noqa: E402
import eye_zoom_v2 as ez2  # noqa: E402


def g_inv_torch(rp, R, s, iters=30):
    r = torch.where(rp < R, rp / s, rp)
    for _ in range(iters):
        u = r / R
        f = r * (1 + (s - 1) * (1 - u) ** 2) - rp
        d = 1 + (s - 1) * (1 - u) * (1 - 3 * u)
        r = torch.where(rp < R, torch.clamp(r - f / d, 0, R), rp)
    return r


def inverse_torch(p, warp):
    """warp.inverse on a (..., 2) float64 tensor"""
    for c, R in reversed(warp.zooms):
        if warp.s == 1:
            continue
        c = torch.as_tensor(c, dtype=p.dtype, device=p.device)
        d = p - c
        r = torch.linalg.norm(d, dim=-1)
        r2 = g_inv_torch(r, R, warp.s)
        f = torch.where(r > 0, r2 / torch.where(r > 0, r, torch.ones_like(r)), torch.ones_like(r))
        p = c + d * f[..., None]
    return p


_GRID = {}


def warp_image_gpu(img, warp):
    """img: (512, 512, 3) uint8 tensor on the GPU -> the warped image, uint8 (as eye_zoom.warp_image, bilinear)"""
    h, w = img.shape[:2]
    key = (h, w, img.device)
    if key not in _GRID:
        ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=torch.float64),
                                torch.arange(w, device=img.device, dtype=torch.float64), indexing="ij")
        _GRID[key] = torch.stack([xs + 0.5, ys + 0.5], -1)
    src = inverse_torch(_GRID[key], warp)  # pixel units, centres at +0.5
    grid = torch.stack([src[..., 0] / w * 2 - 1, src[..., 1] / h * 2 - 1], -1).float()[None]
    inv = (255.0 - img.permute(2, 0, 1).float())[None]  # white outside: sample 255 - x with zero padding
    out = torch.nn.functional.grid_sample(inv, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return torch.clamp(torch.round(255.0 - out[0]), 0, 255).to(torch.uint8).permute(1, 2, 0)


class Zoomer:
    def __init__(self, args, device):
        import json

        import model.image_features_models as models
        import utils.sketch_utils as su
        from utils.get_data import normalize_control_points

        self.su, self.normalize = su, normalize_control_points
        self.args, self.device = args, device
        self.eyes = [e["eye"] for e in json.loads(Path(args.eyes).read_text())]
        self.masked = np.load(args.masked, mmap_mode="r")
        self.net = models.CLIPMidlleFeutures(device, 3).to(device)
        self.counts = []

    def features_of(self, img_uint8):
        return self.net(Image.fromarray(img_uint8)).to(torch.float32)

    def __call__(self, points, images, features, index, step):
        rng = np.random.default_rng([self.args.seed, step])
        k = 0
        if self.args.zoom_prob <= 0:
            self.counts.append(0)
            return points, images, features
        points, images, features = points.clone(), images.clone(), features.clone()
        for j, i in enumerate(index.tolist()):
            fi = self.feature_index[i]
            draw, s = rng.random(), rng.uniform(self.args.zoom_min, self.args.zoom_max)
            comps = self.eyes[fi]
            if not comps or draw >= self.args.zoom_prob:
                continue
            warp = ez.Warp([e["centre"] for e in comps], [e["radius"] for e in comps], s)
            img = torch.from_numpy(np.ascontiguousarray(self.masked[fi])).to(self.device)
            features[j] = self.features_of(warp_image_gpu(img, warp).cpu().numpy()).to(features.device)
            cw = self.args.canvas_width
            pix = self.su.denormalize_points(points[j][None].double(), self.args.scaling_factor, cw)[0].numpy()
            scale = ez.CANVAS / cw
            moved = np.stack([ez2.forward_fit(stroke * scale, warp) / scale for stroke in pix])
            cp = torch.from_numpy(moved).float().to(self.device)
            points[j] = self.normalize(cp, cw, self.args.scaling_factor).to(points.device)
            rendered, _ = self.su.rander_image_from_points(cp[None], cw, self.args.canvas_height)
            images[j] = rendered[0].to(images.device).to(images.dtype)
            k += 1
        self.counts.append(k)
        return points, images, features


class IndexedData:
    """the DataLoader with the sample indices (for the zoom); yields (points, images, features, index)"""

    def __init__(self, dataset, sampler):
        self.dataset, self.sampler = dataset, sampler

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        for idx in self.sampler:
            items = [self.dataset[i] for i in idx]
            yield (torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]),
                   torch.stack([x[2] for x in items]), torch.tensor(idx))


class TrainLoopZoom(train_n.TrainLoopN):
    def __init__(self, args, model, diffusion, data, sampler, zoomer):
        self.zoomer = zoomer
        super().__init__(args, model, diffusion, data, sampler)

    def run_loop(self):
        loop = self
        data = self.data

        class Wrapped:
            def __len__(self):
                return len(data)

            def __iter__(self):
                for points, images, features, index in data:
                    step = loop.step + loop.resume_step
                    yield loop.zoomer(points, images, features, index, step)
                    if (step + 1) % loop.args.loss_every == 0:
                        path = Path(loop.args.save_dir) / "zoom.csv"
                        new = not path.exists()
                        with path.open("a", newline="") as f:
                            w = csv.writer(f)
                            if new:
                                w.writerow(["step", "zoomed_per_batch"])
                            w.writerow([step + 1, float(np.mean(loop.zoomer.counts))])
                        loop.zoomer.counts = []

        self.data = Wrapped()
        try:
            return super().run_loop()
        finally:
            self.data = data


def main():
    extra = {"--zoom_prob": float, "--zoom_min": float, "--zoom_max": float, "--eyes": str, "--masked": str}
    vals, rest = {}, [sys.argv[0]]
    argv = sys.argv[1:]
    k = 0
    while k < len(argv):
        if argv[k] in extra:
            vals[argv[k][2:]] = extra[argv[k]](argv[k + 1])
            k += 2
        else:
            rest.append(argv[k])
            k += 1
    sys.argv = rest
    args = train_n.parse()
    for key, v in vals.items():
        setattr(args, key, v)
    for key in ("zoom_prob", "zoom_min", "zoom_max", "eyes", "masked"):
        if not hasattr(args, key):
            raise SystemExit(f"--{key} is required")
    fixseed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    args_path = Path(args.save_dir) / "args.json"
    import json

    if not args_path.exists():
        args_path.write_text(json.dumps(vars(args), indent=4, sort_keys=True))
    else:
        saved = json.loads(args_path.read_text())
        changed = {k for k in vars(args) if k not in ("num_steps", "micro_batch") and saved.get(k) != vars(args)[k]}
        if changed:
            raise SystemExit(f"{args_path}: resume with other arguments {sorted(changed)}")
    dist_util.setup_dist(args.device)
    from diffusion import logger

    logger.configure(dir=args.save_dir, format_strs=["stdout"])
    dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                              args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                              args.cache_path_dir or args.save_dir, args.data_name)
    print(f"samples per n {describe(dataset)}", flush=True)
    sampler = BucketBatchSampler(dataset.n, args.batch_size, args.seed)
    zoomer = Zoomer(args, dist_util.dev())
    zoomer.feature_index = dataset.feature_index
    if len(zoomer.eyes) != len(dataset.features) or zoomer.masked.shape[0] != len(dataset.features):
        raise SystemExit("eyes / masked do not match the cache's images")
    data = IndexedData(dataset, sampler)
    model = create_model(args)
    diffusion = create_gaussian_diffusion(args)
    model.to(dist_util.dev())
    TrainLoopZoom(args, model, diffusion, data, sampler, zoomer).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
