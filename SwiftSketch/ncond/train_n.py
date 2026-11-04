"""Fine-tuning SwiftSketch, optionally with the stroke count n as a condition.

Options are those of train/train_SwiftSketch.py (utils/parser_util.py, the same
defaults) plus:

    --list FILE            "class file.npz" per line
    --data_root DIR        the npz are DIR/<class>/<file>
    --keys K [K ...]       SVG keys, e.g. svg_32s (condition i) or svg_16s svg_24s svg_32s
    --n_values N [N ...]   stroke counts of the n table (empty: the official model, no n)
    --init_checkpoint P    start from this checkpoint (the public model000450000.pt);
                           non-strict for the n table only, a new optimizer, step 0
    --yield_every S        every S steps: if another user's process is on this GPU
                           ($CUDA_VISIBLE_DEVICES, a UUID) or SAVE_DIR/STOP exists,
                           save the checkpoint and exit with code 3
    --keep_last K          keep the K latest model/opt pairs (0: all)
    --loss_every S         mean losses of the last S steps into SAVE_DIR/loss.csv
    --micro_batch M        forward/backward in chunks of M samples, gradients accumulated
                           (the same update as one batch of --batch_size: the loss is a
                           mean over the batch); the LPIPS of the official loss puts 10
                           images per sample through VGG with gradients, which does not
                           fit a 48 GB GPU at 32 per batch

Resume: if SAVE_DIR holds modelNNNNNNNNN.pt, the latest one and its opt file are
loaded (strict) and training continues to --num_steps total steps; the order of
batches restarts with the epoch of the step reached (not the exact next batch).
The model / diffusion / loss settings not given on the command line are those of
--base_args (the public args.json), so the fine-tuning uses the same diffusion.

Usage (from SwiftSketch/):
    CUDA_VISIBLE_DEVICES=<uuid> python -m ncond.train_n --save_dir DIR --list L --data_root R \
        --keys svg_16s svg_24s svg_32s --n_values 16 24 32 \
        --init_checkpoint save/sketch-diffusion/model000450000.pt --num_steps 50000
"""

import csv
import getpass
import json
import os
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusion import logger
from train.training_loop import TrainLoop, find_resume_checkpoint, log_loss_dict, parse_resume_step_from_filename
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_gaussian_diffusion
from utils.parser_util import (add_base_options, add_data_options, add_diffusion_options, add_loss_options,
                               add_model_options, add_sketch_options, add_training_options, add_wandb_options)

from ncond.data_n import BucketBatchSampler, create_data_set, describe
from ncond.model_n import create_model, load_pretrained

YIELD_EXIT = 3


def parse():
    parser = ArgumentParser()
    for add in (add_base_options, add_data_options, add_model_options, add_diffusion_options,
                add_training_options, add_sketch_options, add_loss_options, add_wandb_options):
        add(parser)
    group = parser.add_argument_group("ncond")
    group.add_argument("--list", required=True)
    group.add_argument("--data_root", required=True)
    group.add_argument("--keys", nargs="+", required=True)
    group.add_argument("--n_values", nargs="*", type=int, default=[])
    group.add_argument("--init_checkpoint", default="")
    group.add_argument("--base_args", default="save/sketch-diffusion/args.json")
    group.add_argument("--yield_every", type=int, default=50)
    group.add_argument("--keep_last", type=int, default=2)
    group.add_argument("--loss_every", type=int, default=50)
    group.add_argument("--micro_batch", type=int, default=16)
    explicit = {a.dest for a in parser._actions
                if any(opt in sys.argv[1:] or any(x.startswith(opt + "=") for x in sys.argv[1:])
                       for opt in a.option_strings)}
    args = parser.parse_args()
    base = json.loads(Path(args.base_args).read_text())
    for group_name in ("dataset", "model", "diffusion", "sketch", "loss"):
        for action in next(g for g in parser._action_groups if g.title == group_name)._group_actions:
            if action.dest in base and action.dest not in explicit:
                setattr(args, action.dest, base[action.dest])
    if args.n_values and any(int(re.sub(r"\D", "", k)) not in args.n_values for k in args.keys):
        parser.error(f"keys {args.keys} not covered by --n_values {args.n_values}")
    args.num_paths = max(int(re.sub(r"\D", "", k)) for k in args.keys)
    return args


def other_users(uuid):
    if not uuid or not uuid.startswith("GPU-"):
        return []
    me = getpass.getuser()
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.splitlines()
    users = set()
    for row in rows:
        gpu, pid = [x.strip() for x in row.split(",")]
        if gpu == uuid:
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if user != me:
                users.add(user or "?")
    return sorted(users)


class TrainLoopN(TrainLoop):
    def __init__(self, args, model, diffusion, data, sampler):
        self.sampler = sampler
        super().__init__(args, model, diffusion, data)
        self.gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")

    def _load_and_sync_parameters(self):
        latest = find_resume_checkpoint(self.args.save_dir)
        if latest:
            self.resume_step = parse_resume_step_from_filename(latest)
            print(f"resume from {latest} (step {self.resume_step})", flush=True)
            self.model.load_state_dict(dist_util.load_state_dict(latest, map_location=dist_util.dev()))
        elif self.args.init_checkpoint:
            missing = load_pretrained(self.model, self.args.init_checkpoint)
            print(f"initialized from {self.args.init_checkpoint}; new parameters {missing}", flush=True)
        else:
            print("no checkpoint: training from scratch", flush=True)

    def _load_optimizer_state(self):
        opt = Path(self.args.save_dir) / f"opt{self.resume_step:09d}.pt"
        if not opt.exists():
            raise SystemExit(f"resume: {opt} is missing")
        self.opt.load_state_dict(dist_util.load_state_dict(str(opt), map_location=dist_util.dev()))

    def forward_backward(self, target_rendered_images, target_control_points, image_features, step, resume_step):
        self.mp_trainer.zero_grad()
        bs = target_rendered_images.shape[0]
        micro = self.args.micro_batch or bs
        for start in range(0, bs, micro):
            part = slice(start, min(start + micro, bs))
            size = part.stop - part.start
            t, weights = self.schedule_sampler.sample(size, dist_util.dev())
            losses = self.diffusion.training_losses(self.model, target_control_points[part],
                                                    target_rendered_images[part], image_features[part],
                                                    t, step, resume_step)
            loss = (losses["loss"] * weights).mean() * size / bs
            log_loss_dict(self.diffusion, t, {k: v * weights for k, v in losses.items()})
            self.mp_trainer.backward(loss)

    def save(self):
        super().save()
        print(f"saved step {self.step + self.resume_step}", flush=True)
        if self.args.keep_last:
            steps = sorted(int(m.group(1)) for f in os.listdir(self.save_dir)
                           if (m := re.match(r"model(\d+)\.pt$", f)))
            for s in steps[:-self.args.keep_last]:
                for prefix in ("model", "opt"):
                    Path(self.save_dir, f"{prefix}{s:09d}.pt").unlink(missing_ok=True)

    def should_yield(self):
        if Path(self.save_dir, "STOP").exists():
            return "STOP file"
        others = other_users(self.gpu)
        return f"other users on {self.gpu}: {','.join(others)}" if others else ""

    def flush_losses(self, rows):
        path = Path(self.save_dir) / "loss.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                writer.writeheader()
            writer.writerows(rows)

    def run_loop(self):
        total = self.resume_step
        batches_per_epoch = len(self.data)
        window, started = [], time.time()
        while total < self.args.num_steps:
            self.sampler.set_epoch(total // batches_per_epoch)
            for batch in self.data:
                if total >= self.args.num_steps:
                    break
                points, images, features = batch
                images = images.permute(0, 3, 1, 2).to(self.device)
                self.run_step(images, points.to(self.device), features.to(self.device),
                              step=self.step, resume_step=self.resume_step)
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
                        sys.exit(YIELD_EXIT)
        if not Path(self.save_dir, f"model{total:09d}.pt").exists():
            self.save()
        print(f"DONE step {total}", flush=True)


def main():
    args = parse()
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
    logger.configure(dir=args.save_dir, format_strs=["stdout"])  # messages only; losses go to loss.csv

    dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                              args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                              args.cache_path_dir or args.save_dir, args.data_name)
    print(f"samples per n {describe(dataset)}", flush=True)
    sampler = BucketBatchSampler(dataset.n, args.batch_size, args.seed)
    data = DataLoader(dataset, batch_sampler=sampler, pin_memory=True)

    model = create_model(args)
    diffusion = create_gaussian_diffusion(args)
    model.to(dist_util.dev())
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    TrainLoopN(args, model, diffusion, data, sampler).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
