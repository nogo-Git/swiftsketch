"""Fine-tuning the SwiftSketch refinement network, optionally with n as a condition.

The refinement network is the same SwiftSketch model at t = 0: it maps the diffusion
output to the teacher sketch, with the loss of the official refinement training
(refine_model/train_refine/training_loop_refine_model.py, training_losses: LPIPS of the
rendered output against the rendered teacher; L1 weight 0 in the public args.json).

Data: the training data of the diffusion model (ncond/data_n.py, the same --list,
--data_root, --keys and cache) plus --points, the diffusion output of the fine-tuned
diffusion model for every sample in the same order (ncond/generate_n.py --points_from).

Options are those of ncond/train_n.py (--base_args defaults to the public refinement
args.json, --init_checkpoint to the public refinement model) plus --points. Batches,
micro-batches, saving, resume and yielding (exit 3) work as in ncond/train_n.py.

Usage (from SwiftSketch/):
    CUDA_VISIBLE_DEVICES=<uuid> python -m ncond.train_refine_n --points P --save_dir DIR
        --list L --data_root R --keys ... --n_values ... --cache_path_dir DIFFUSION_DIR
        --init_checkpoint save/refinement-network/model000430000.pt --num_steps 10000
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from diffusion import logger
from ncond import train_n
from ncond.data_n import BucketBatchSampler, create_data_set, describe
from ncond.model_n import create_model
from refine_model.train_refine.training_loop_refine_model import TrainLoop as RefineLoop
from refine_model.train_refine.training_loop_refine_model import log_loss_dict
from utils import dist_util
from utils.fixseed import fixseed


class RefineDataset(Dataset):
    def __init__(self, base, diffusion_points):
        if len(diffusion_points) != len(base):
            raise SystemExit(f"{len(diffusion_points)} diffusion outputs for {len(base)} samples")
        for i in range(len(base)):
            if diffusion_points[i].shape != base.points[i].shape:
                raise SystemExit(f"sample {i}: diffusion output {tuple(diffusion_points[i].shape)} "
                                 f"vs teacher {tuple(base.points[i].shape)}")
        self.base, self.diffusion_points, self.n = base, diffusion_points, base.n

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        points, image, features = self.base[i]
        return points, image, self.diffusion_points[i], features


class RefineLoopN(RefineLoop):
    _load_and_sync_parameters = train_n.TrainLoopN._load_and_sync_parameters
    _load_optimizer_state = train_n.TrainLoopN._load_optimizer_state
    should_yield = train_n.TrainLoopN.should_yield
    flush_losses = train_n.TrainLoopN.flush_losses

    def __init__(self, args, model, data, sampler):
        self.sampler = sampler
        super().__init__(args, model, data, None, None)
        self.gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")

    def forward_backward(self, images, points, diffusion_points, features, step, resume_step):
        self.mp_trainer.zero_grad()
        bs = images.shape[0]
        micro = self.args.micro_batch or bs
        for start in range(0, bs, micro):
            part = slice(start, min(start + micro, bs))
            size = part.stop - part.start
            t = torch.zeros(size, dtype=torch.long, device=dist_util.dev())
            losses = self.training_losses(self.model, points[part], diffusion_points[part], images[part],
                                          features[part], t, step, resume_step)
            log_loss_dict(losses)
            self.mp_trainer.backward(losses["loss"].mean() * size / bs)

    def save(self):
        super().save()
        print(f"saved step {self.step + self.resume_step}", flush=True)
        if self.args.keep_last:
            steps = sorted(int(m.group(1)) for f in os.listdir(self.save_dir)
                           if (m := re.match(r"model(\d+)\.pt$", f)))
            for s in steps[:-self.args.keep_last]:
                for prefix in ("model", "opt"):
                    Path(self.save_dir, f"{prefix}{s:09d}.pt").unlink(missing_ok=True)

    def run_loop(self):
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
                window.append({"n": points.shape[1], **{k: float(v) for k, v in current.name2val.items()
                                                        if k in ("loss", "LPIPS", "L1_points")}})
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
                    print(f"step {total} loss {row['loss']:.5f} ({row['seconds']} s)", flush=True)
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
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--points", required=True)
    known, rest = pre.parse_known_args()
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
    dist_util.setup_dist(args.device)
    logger.configure(dir=args.save_dir, format_strs=["stdout"])

    base = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                           args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                           args.cache_path_dir or args.save_dir, args.data_name)
    dataset = RefineDataset(base, torch.load(args.points)["points"])
    print(f"samples per n {describe(base)}", flush=True)
    sampler = BucketBatchSampler(dataset.n, args.batch_size, args.seed)
    data = DataLoader(dataset, batch_sampler=sampler, pin_memory=True)
    model = create_model(args)
    model.to(dist_util.dev())
    RefineLoopN(args, model, data, sampler).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
