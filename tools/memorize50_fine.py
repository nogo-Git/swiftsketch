"""Finer image features for (iii) 500 (the user's request of 12/16, (A)): a zero-initialized branch on the same 50
images, fine-tuned as the lr 2e-5 run of tools/memorize50.py; the branch alone at lr 1e-4.

Model (FineN, a SwiftSketchN): after each of the 8 decoder layers, a cross-attention from the stroke tokens to
the tokens of an extra feature map, added to the residual through a Linear initialized to 0 (so at step 0 the
model is (iii) 500's): q = LayerNorm(x); memory = LayerNorm(Linear(C -> 512)(tokens) + fixed 2-D sin-cos
position); x = x + Linear_0(MultiheadAttention(q, memory)). The extra map rides in the image features: per image
cat(layer4 features (1024 x 14 x 14), extra map reshaped to (C * H * W / 196) x 14 x 14), so the cache, the
loader and the condition dropout of classifier-free guidance (one mask for both) stay as they are.

    A1_layer2   CLIP RN101 layer2 of the same masked 224 image (512 x 28 x 28, 16 px of the 512 canvas a token)
    A0_layer4   the control: the same branch on the layer4 features themselves (1024 x 14 x 14)
The 'layer4' of this repository is the output of RN101's layer3 (CLIPMidlleFeutures index 3, 1024 x 14 x 14);
'layer2' here is index 2 (512 x 28 x 28), computed as tools/swiftsketch_features.py (create_masked_image, the
same preprocessing); check compares our index-3 map with the npz's features.

Training  ncond.train_n with memorize50's flags (50 images, n 16 24 32, batch 32, micro 16, 10,000 steps, from
          (iii) 500's milestones/model000010000.pt, new optimizer); AdamW in two groups: the branch (fine_*) 1e-4,
          the rest 2e-5. The npz of the 50 images are copied to OUT/data/<cond>/<class>/<file> with the packed
          features under CLIPMiddle_layer4_features.
Lock      drive takes OUT/locks/<cond>.lock (run, host, pid; tools/run_lock.py) and stops (4) if a live driver
          holds it; train runs only under that driver; a move releases it just before the next driver starts.
Saving    train_n saves into LOCAL/runs/<cond> on the training host's disk (/tmp; the user's request of 12/16,
          /home was slow); the driver copies the planned save points' model, args.json and (every 5 min) loss.csv
          to OUT/runs/<cond>, puts OUT's STOP into the local dir, and on a move rsyncs the local dir host to host.
Step 0    the FineN with the branch at 0, saved as OUT/runs/<cond>/init/model000000000.pt (outside the save dir:
          train_n would resume from it)
Per save point (0, 1K, 2K, 3K, 5K, 10K): memorize50's evalstep (gen guidance 2.5, at 0 and 10K also 1.0;
          one step t = 1, 5, 11) and memorize50_lr's tloss (t = 0..49), plus the norm of each fine_out Linear.
watch     as memorize50_lr: loss divergence (NaN, 3 rows > 1.3 x the step-50 loss) or the outline retention
          0.20 (mean of n) / 0.25 (one n) below step 0 -> runs/<cond>/STOP and OUT/stopped_<cond>.txt
score     memorize50.score + tloss report + the comparison with the fine-tuned 2e-5 (memorize50/per_image.csv):
          R_elem, R_out, eyes, nose retention of gen (guidance 2.5)

    prepare COND | init COND | check | launch COND... | queue COND... [--exclude UUID...] | drive COND --gpu UUID
    | train COND ARGS | evalstep COND STEP | tloss COND STEP | watch | score [HOST...]
Evaluations (12/16 15:45 on): their images on the host's disk (EVAL_LOCAL, tools/local_eval.py); score HOST...
pulls them from the training hosts into this host's EVAL_LOCAL, scores there and rsyncs the results to OUT.
OUT = outputs/swiftsketch_eval/memorize50_fine (MEM_FINE_OUT to change it).
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memorize50 as m  # noqa: E402
import memorize50_lr as ml  # noqa: E402  (its import points m.OUT at its own run; set again below)
import local_eval as le  # noqa: E402
import run_lock  # noqa: E402

OUT = Path(os.environ.get("MEM_FINE_OUT", m.trs.EV / "memorize50_fine"))
os.environ["MEM_OUT"] = str(OUT)
OLD = m.trs.EV / "memorize50"
V2_ROOT = m.trs.D / "v2_teacher_3000_final"  # memorize50's iii500 root (memorize50_arch's import replaces m.CONDS)
INIT = m.R3 / "cond_iii/milestones/model000010000.pt"
CONDS = {"A1_layer2": {"root": OUT / "data/A1_layer2", "teacher": "teacher_V2", "index": 2, "shape": (512, 28, 28)},
         "A0_layer4": {"root": OUT / "data/A0_layer4", "teacher": "teacher_V2", "index": 3, "shape": (1024, 14, 14)}}
m.OUT = OUT
if "iii500" in m.CONDS:  # score's alphas_cumprod reads (iii) 500's args.json: cache it before CONDS changes
    m.alphas_cumprod()
m.CONDS = CONDS
m.STEPS = (0, 1000, 2000, 3000, 5000, 10000)
m.G1_STEPS = (0, 10000)
m.TOTAL = 10000
LR, BRANCH_LR = "2e-5", 1e-4
FLAGS = list(m.TRAIN_FLAGS)
FLAGS[FLAGS.index("--lr") + 1] = LR  # memorize50_lr's import set m.TRAIN_FLAGS to its 1e-4
SCRIPT = Path(__file__).resolve()
COARSE = (1024, 14, 14)
FEATURES_KEY = "CLIPMiddle_layer4_features"
log = m.log


def model_path(cond, step):
    if step == 0:
        return OUT / "runs" / cond / "init/model000000000.pt"
    return OUT / "runs" / cond / f"model{step:09d}.pt"


m.model_path = model_path


def stop_file(cond):
    return OUT / "runs" / cond / "STOP"


def tloss_path(cond, step):
    return OUT / "tloss" / f"{cond}_s{step}.json"


def failed(cond, kind, step):
    return OUT / "done" / f"{kind}_{cond}_s{step}.failed"


# ---------------------------------------------------------------- packing

def pack(coarse, fine):
    """(1024, 14, 14), (C, H, W) -> (1024 + C * H * W / 196, 14, 14)"""
    import torch

    c, h, w = COARSE
    assert tuple(coarse.shape) == COARSE and (fine.numel() % (h * w)) == 0
    return torch.cat([coarse, fine.reshape(-1, h, w)], 0)


def unpack(packed, shape):
    """(B, 1024 + ..., 14, 14) -> (B, 1024, 14, 14), (B, *shape)"""
    return packed[:, :COARSE[0]], packed[:, COARSE[0]:].reshape(packed.shape[0], *shape)


def sincos2d(h, w, d):
    """(h * w, 1, d) fixed 2-D sin-cos position (half of d for y, half for x)"""
    import torch

    def one(n, dim):
        pos = torch.arange(n, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        out = torch.zeros(n, dim)
        out[:, 0::2], out[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return out

    y, x = one(h, d // 2), one(w, d // 2)
    return torch.cat([y[:, None, :].expand(h, w, d // 2), x[None, :, :].expand(h, w, d // 2)], -1).reshape(h * w, 1, d)


# ---------------------------------------------------------------- model

def fine_class():
    import torch.nn as nn

    from ncond.model_n import SwiftSketchN

    class FineN(SwiftSketchN):
        def __init__(self, n_values, fine_shape, **kwargs):
            super().__init__(n_values, **kwargs)
            assert self.arch == "trans_dec" and not self.emb_trans_dec
            self.fine_shape = tuple(fine_shape)
            c, h, w = self.fine_shape
            d, layers = self.latent_dim, len(self.seqTransDecoder.layers)
            self.fine_proj = nn.Linear(c, d)
            self.fine_norm = nn.LayerNorm(d)
            self.register_buffer("fine_pos", sincos2d(h, w, d), persistent=False)
            self.fine_q_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.fine_attn = nn.ModuleList([nn.MultiheadAttention(d, self.num_heads, dropout=self.dropout)
                                            for _ in range(layers)])
            self.fine_out = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
            for lin in self.fine_out:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

        def forward(self, x, timesteps, image_features=None, uncond=False, scale=None):
            """SwiftSketch.forward (trans_dec, emb_trans_dec 0) with the branch after each decoder layer"""
            self.embed_timestep.n = x.shape[1]
            x = self.input_process(x)
            emb = self.embed_timestep(timesteps)
            packed = self.mask_cond(image_features, force_mask=uncond)  # one mask for both maps
            coarse, fine = unpack(packed, self.fine_shape)
            emb_ca = emb + self.embed_image_ca(coarse)
            out = self.sequence_pos_encoder(x)
            memory = self.fine_norm(self.fine_proj(fine.flatten(2).permute(2, 0, 1)) + self.fine_pos)
            for i, layer in enumerate(self.seqTransDecoder.layers):
                out = layer(out, emb_ca)
                att, _ = self.fine_attn[i](self.fine_q_norm[i](out), memory, memory, need_weights=False)
                out = out + self.fine_out[i](att)
            if self.seqTransDecoder.norm is not None:
                out = self.seqTransDecoder.norm(out)
            return self.output_process(out)

    return FineN


def create_model(args):
    from ncond import model_n
    from utils.model_util import get_model_args

    if getattr(args, "fine_shape", None):
        return fine_class()(args.n_values, args.fine_shape, **get_model_args(args))
    return model_n.create_model(args)


def load_pretrained(model, path):
    """(iii) 500's checkpoint (the branch missing) or one of ours (all keys)"""
    import torch

    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("clip_model.")]
    if unexpected or any(not k.startswith("fine_") for k in missing):
        raise RuntimeError(f"checkpoint {path}: missing {missing}, unexpected {unexpected}")
    return missing


def branch_norms(model):
    return [float(lin.weight.norm()) for lin in model.fine_out]


def patch_loading():
    sys.path.insert(0, str(m.SS))
    os.chdir(m.SS)
    import ncond.generate_n as gen

    gen.create_model = create_model
    gen.load_pretrained = load_pretrained


# ---------------------------------------------------------------- data (GPU)

def prepare(cond):
    """OUT/data/<cond>/<class>/<file>: the npz of the 50 images with the packed features"""
    import torch

    sys.path.insert(0, str(m.SS))
    os.chdir(m.SS)
    import model.image_features_models as models
    import utils.sketch_utils as utils

    dev = torch.device("cuda")
    net = models.CLIPMidlleFeutures(dev, 3).to(dev)
    worst = 0.0
    for c, f in m.items():
        dst = CONDS[cond]["root"] / c / f
        src = V2_ROOT / c / f
        with np.load(src, allow_pickle=True) as d:
            data = {k: d[k] for k in d.files}
        entry = utils.load_entry(str(src))  # the image is stored encoded; as tools/swiftsketch_features.py
        image = utils.create_masked_image(entry["image"], entry["mask"])
        x = net.image_preprocessing(image)
        with torch.no_grad():
            images = torch.stack([net.normalize_transform(img) for img in x]).to(dev)
            _, maps = net.forward_inspection_clip_resnet(images)
        coarse = torch.as_tensor(data[FEATURES_KEY], dtype=torch.float32)
        ours = maps[3][0].float().cpu()
        worst = max(worst, float((ours - coarse).abs().max()))
        fine = maps[CONDS[cond]["index"]][0].float().cpu()
        assert tuple(fine.shape) == CONDS[cond]["shape"], fine.shape
        data[FEATURES_KEY] = pack(coarse, fine).numpy()
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, **data)
    (OUT / "data" / f"{cond}.json").write_text(json.dumps(
        {"images": len(m.items()), "index": CONDS[cond]["index"], "shape": CONDS[cond]["shape"],
         "max_abs_diff_index3_vs_npz": worst}) + "\n")
    print(f"prepare {cond}: {len(m.items())} images; index-3 map vs the npz features: max abs diff {worst:.2e}")
    return 0


# ---------------------------------------------------------------- training

def train_args(cond, argv):
    from ncond import train_n

    sys.argv = ["train_n", *argv]
    args = train_n.parse()
    args.fine_shape = list(CONDS[cond]["shape"])
    args.branch_lr = BRANCH_LR
    return args


def init(cond):
    """the step-0 checkpoint: (iii) 500 with the branch at 0"""
    import torch

    patch_loading()
    from utils.fixseed import fixseed

    args = train_args(cond, data_flags(cond))
    fixseed(args.seed)
    model = create_model(args)
    missing = load_pretrained(model, str(INIT))
    assert all(v == 0 for v in branch_norms(model))
    path = model_path(cond, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    saved = {k: v for k, v in vars(args).items()}
    (path.parent / "args.json").write_text(json.dumps(saved, indent=4, sort_keys=True))
    print(f"init {cond}: {path}, new parameters {len(missing)} tensors")
    return 0


def train(cond, argv):
    """ncond.train_n with FineN, the branch in its own AdamW group (BRANCH_LR); only under the driver holding the
    run's lock"""
    if not run_lock.held_by(locks(), cond, os.getppid()):
        raise SystemExit(f"train {cond}: not started by the driver holding {run_lock.path(locks(), cond)} "
                         f"({run_lock.read(locks(), cond)}); start it with launch / queue (start_driver -> drive)")
    patch_loading()
    import train.training_loop as tl
    from ncond import train_n

    parse = train_n.parse
    built = {}

    def parse_fine():
        args = parse()
        args.fine_shape = list(CONDS[cond]["shape"])
        args.branch_lr = BRANCH_LR
        return args

    def create(args):
        built["model"] = create_model(args)
        return built["model"]

    adamw = tl.AdamW

    def grouped(params, lr, weight_decay):
        params = list(params)
        branch = {id(p) for n, p in built["model"].named_parameters() if n.startswith("fine_")}
        groups = [{"params": [p for p in params if id(p) not in branch], "lr": lr},
                  {"params": [p for p in params if id(p) in branch], "lr": BRANCH_LR}]
        assert len(groups[1]["params"]) == len(branch) > 0
        print(f"AdamW groups: {len(groups[0]['params'])} tensors at {lr}, {len(groups[1]['params'])} (branch) at "
              f"{BRANCH_LR}", flush=True)
        return adamw(groups, lr=lr, weight_decay=weight_decay)

    train_n.parse = parse_fine
    train_n.create_model = create
    train_n.load_pretrained = load_pretrained
    tl.AdamW = grouped
    sys.argv = ["train_n", *argv]
    return train_n.main()


def data_flags(cond, local=False):
    """train_n's flags; local: the save dir on this host's disk (LOCAL), the data cache read from OUT"""
    save = local_dir(cond) if local else OUT / "runs" / cond
    extra = ["--cache_path_dir", str(OUT / "runs" / cond)] if local else []
    return ["--save_dir", str(save), "--list", str(OUT / "lists/mem50.txt"),
            "--data_root", str(CONDS[cond]["root"]), *FLAGS, "--init_checkpoint", str(INIT),
            "--num_steps", str(m.TOTAL), *extra]


# ---------------------------------------------------------------- the local save dir (the user's request of 12/16:
# /home was slow; only the planned save points go to /home)

LOCAL = Path(os.environ.get("MEM_FINE_LOCAL", "/tmp/takei_memorize50_fine"))
EVAL_LOCAL = LOCAL / "eval"


def local_dir(cond):
    return LOCAL / "runs" / cond


def ckpt_steps(d):
    return sorted(int(p.stem[5:]) for p in Path(d).glob("model*.pt") if p.stem[5:].isdigit())


def seed_local(cond):
    """an empty local save dir gets the latest checkpoint pair of OUT/runs/<cond> (to resume from)"""
    loc, home = local_dir(cond), OUT / "runs" / cond
    loc.mkdir(parents=True, exist_ok=True)
    if ckpt_steps(loc):
        return None
    steps = [s for s in ckpt_steps(home) if (home / f"opt{s:09d}.pt").exists()]
    if not steps:
        return None
    s = steps[-1]
    for prefix in ("model", "opt"):
        shutil.copy2(home / f"{prefix}{s:09d}.pt", loc / f"{prefix}{s:09d}.pt")
    return s


def copy_atomic(src, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def sync_home(cond, last_loss=[0.0], every=300):
    """the planned save points' model (not opt) and args.json to OUT/runs/<cond>; loss.csv every 5 min; STOP of
    OUT/runs/<cond> into the local dir. A checkpoint is copied once its opt file is there and both are 30 s old."""
    loc, home = local_dir(cond), OUT / "runs" / cond
    copied = []
    if (loc / "args.json").exists() and not (home / "args.json").exists():
        copy_atomic(loc / "args.json", home / "args.json")
    now = time.time()
    for s in m.STEPS:
        if not s:
            continue
        src, opt, dst = loc / f"model{s:09d}.pt", loc / f"opt{s:09d}.pt", home / f"model{s:09d}.pt"
        if src.exists() and opt.exists() and not dst.exists() and \
                now - max(src.stat().st_mtime, opt.stat().st_mtime) > 30:
            copy_atomic(src, dst)
            copied.append(s)
    if (loc / "loss.csv").exists() and now - last_loss[0] > every:
        copy_atomic(loc / "loss.csv", home / "loss.csv")
        last_loss[0] = now
    if stop_file(cond).exists() and not (loc / "STOP").exists():
        shutil.copy2(stop_file(cond), loc / "STOP")
    return copied


# ---------------------------------------------------------------- check (GPU)

def check():
    """the branch at 0 gives (iii) 500's output; one mask for both maps; the AdamW groups"""
    import argparse

    import torch

    patch_loading()
    from ncond import model_n
    from utils.fixseed import fixseed

    lines = []
    base = json.loads((OLD / "runs/iii500/args.json").read_text())
    torch.manual_seed(0)
    for cond, spec in CONDS.items():
        args = argparse.Namespace(**{**base, "device": 0, "use_wandb": 0})
        plain = model_n.create_model(args)
        model_n.load_pretrained(plain, str(INIT))
        args.fine_shape = list(spec["shape"])
        fixseed(args.seed)
        fine = create_model(args)
        load_pretrained(fine, str(INIT))
        plain.eval().cuda()
        fine.eval().cuda()
        x = torch.randn(6, 24, 4, 2, device="cuda")
        t = torch.randint(0, 50, (6,), device="cuda")
        coarse = torch.randn(6, *COARSE, device="cuda")
        extra = torch.randn(6, *spec["shape"], device="cuda")
        packed = torch.stack([pack(a, b) for a, b in zip(coarse, extra)])
        a0, b0 = unpack(packed, spec["shape"])
        assert torch.equal(a0, coarse) and torch.equal(b0, extra)
        with torch.no_grad():
            d_cond = (plain(x, t, coarse) - fine(x, t, packed)).abs().max().item()
            d_unc = (plain(x, t, coarse, uncond=True) - fine(x, t, packed, uncond=True)).abs().max().item()
        # the branch is live: a nonzero fine_out changes the output, and the gradient reaches fine_out at 0
        fine.train()
        out = fine(x, t, packed)
        out.square().mean().backward()
        grad = sum(float(lin.weight.grad.norm()) for lin in fine.fine_out)
        # one mask: under training dropout of the condition, masked rows have both maps at 0
        fine.cond_mask_prob = 0.5
        torch.manual_seed(3)
        masked = fine.mask_cond(packed)
        rows = [(masked[i, :1024].abs().sum() == 0, masked[i, 1024:].abs().sum() == 0) for i in range(6)]
        same = all(p == q for p, q in rows)
        params = sum(p.numel() for n, p in fine.named_parameters() if n.startswith("fine_")) / 1e6
        lines.append(f"{cond}: |plain - fine| cond {d_cond:.1e}, uncond {d_unc:.1e}; grad of fine_out at 0 "
                     f"{grad:.2e}; one mask for both maps {same} ({sum(p for p, _ in rows)} of 6 masked); "
                     f"branch {params:.2f}M parameters")
        assert d_cond < 1e-5 and d_unc < 1e-5 and grad > 0 and same
    (OUT / "check.md").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "check.md").write_text("\n".join(f"- {x}" for x in lines) + "\n")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------- launch / drive

def start_driver(cond, host, uuid):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / f"gpu_{cond}.txt").write_text(f"{host} {uuid}\n")
    logf = OUT / "logs" / f"drive_{cond}.log"
    cmd = (f"cd {m.REPO} && setsid -f nohup {m.trs.PY} {SCRIPT} drive {cond} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"{cond}: driver on {host} {uuid}")


def launch(conds, exclude=()):
    lists = OUT / "lists/mem50.txt"
    if not lists.exists():
        lists.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(OLD / "lists/mem50.txt", lists)
    taken = m.running_gpus() | set(exclude)
    for cond in conds:
        free = m.free_gpus(exclude=taken)
        if not free:
            raise SystemExit("no free passed A6000")
        start_driver(cond, *free[0])
        taken.add(free[0][1])
    return 0


def queue(conds, exclude=()):
    """(where the session is) start each condition's driver when a passed A6000 is free; every 5 min"""
    waiting = [c for c in conds if not (OUT / f"gpu_{c}.txt").exists()]
    while waiting:
        free = m.free_gpus(exclude=m.running_gpus() | set(exclude))
        if free:
            launch(waiting[:1], exclude)
            waiting = waiting[1:]
            continue
        time.sleep(300)
    log("queue: all started")
    return 0


def jobs(cond):
    out = []
    for step in m.STEPS:
        if model_path(cond, step).exists():
            if not m.done_path(cond, step).exists():
                out.append(("evalstep", step))
            if not tloss_path(cond, step).exists():
                out.append(("tloss", step))
    return [j for j in out if not failed(cond, *j).exists()]


def locks():
    return OUT / "locks"


def drive(cond, uuid):
    """the one entry of a run's training (launch, queue, a move, by hand: all through start_driver -> drive): takes
    the run's lock (tools/run_lock.py) or stops (4) when a live driver holds it"""
    ok, lock = run_lock.acquire(locks(), cond, f"drive {cond}")
    if not ok:
        log(f"{cond}: not started on {os.uname().nodename} {uuid}: the lock is held by {lock}")
        return 4
    log(f"{cond}: lock taken ({lock['host']} pid {lock['pid']})")
    try:
        return _drive(cond, uuid)
    finally:
        if run_lock.release(locks(), cond):
            log(f"{cond}: lock released")


def _drive(cond, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4", "MEM_FINE_OUT": str(OUT)}
    log(f"{cond} on {uuid} ({os.uname().nodename}), lr {LR}, branch {BRANCH_LR}")
    if stop_file(cond).exists():
        log("STOP is there; not starting")
        return 1
    py = [m.trs.PY, str(SCRIPT)]
    if not (OUT / "data" / f"{cond}.json").exists():
        subprocess.run(py + ["prepare", cond], cwd=m.REPO, env=env, check=True)
    if not (OUT / "runs" / cond / "data.pt").exists():
        subprocess.run([m.trs.PY, "-m", "ncond.data_build_n", *data_flags(cond)], cwd=m.SS, env=env, check=True)
    if not model_path(cond, 0).exists():
        subprocess.run(py + ["init", cond], cwd=m.REPO, env=env, check=True)
    seeded = seed_local(cond)
    if seeded is not None:
        log(f"local save dir {local_dir(cond)} seeded with step {seeded} of {OUT / 'runs' / cond}")
    train = subprocess.Popen(py + ["train", cond, *data_flags(cond, local=True)], cwd=m.SS, env=env)
    log(f"train pid {train.pid}, saving to {local_dir(cond)}")
    evaluating = current = None
    while True:
        code = train.poll()
        for step in sync_home(cond):
            log(f"model {step} copied to {OUT / 'runs' / cond}")
        if evaluating is not None and evaluating.poll() is not None:
            if evaluating.returncode:
                log(f"{current} exited {evaluating.returncode}")
                path = failed(cond, *current)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(time.strftime("%m-%d %H:%M:%S") + "\n")
            evaluating = None
        if evaluating is None:
            todo = jobs(cond)
            if todo:
                current = todo[0]
                log(f"{current[0]} {current[1]}")
                evaluating = subprocess.Popen(py + [current[0], cond, str(current[1])], cwd=m.REPO, env=env)
        if code is not None and evaluating is None and not jobs(cond):
            if (local_dir(cond) / "loss.csv").exists():
                copy_atomic(local_dir(cond) / "loss.csv", OUT / "runs" / cond / "loss.csv")
            pending = [s for s in m.STEPS if s and (local_dir(cond) / f"model{s:09d}.pt").exists()
                       and not model_path(cond, s).exists()]
            if pending:  # saved within the last 30 s: copy and evaluate them first
                time.sleep(30)
                continue
            reason = OUT / f"stopped_{cond}.txt"
            if stop_file(cond).exists():
                log(f"stopped by STOP ({reason.read_text().strip() if reason.exists() else ''})")
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 2
            if code == 0:
                bad = sorted(p.name for p in (OUT / "done").glob(f"*{cond}*.failed"))
                log("all done" + (f"; failed {bad}" if bad else ""))
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 1 if bad else 0
            if code == 3:
                log("train yielded (another user on the GPU); moving")
                while True:
                    free = m.free_gpus(exclude=m.running_gpus() | {uuid})
                    if free:
                        host = free[0][0]
                        if host != os.uname().nodename:  # the local save dir goes host to host, not via /home
                            subprocess.run(["ssh", "-n", host, f"mkdir -p {local_dir(cond)}"], check=True, timeout=60)
                            subprocess.run(["rsync", "-a", f"{local_dir(cond)}/", f"{host}:{local_dir(cond)}/"],
                                           check=True, timeout=3600)
                            log(f"local save dir copied to {host}")
                        run_lock.release(locks(), cond)  # for the driver started next
                        start_driver(cond, *free[0])
                        return 0
                    log("no free passed A6000; retry in 5 min")
                    time.sleep(300)
            log(f"train exited {code}")
            return code
        time.sleep(30)


# ---------------------------------------------------------------- GPU measurements

def watch_path(cond, step):
    return OUT / "watch" / f"{cond}_s{step}.json"


def evalstep(cond, step):
    """memorize50.evalstep with its images on this host's disk (EVAL_LOCAL, the user's request of 12/16); the done
    marker and the outline retention (for watch) go to OUT"""
    patch_loading()
    home = OUT
    local = le.mirror(home, EVAL_LOCAL)
    m.OUT = local
    m.done_path = lambda c, s: home / "done" / f"{c}_s{s}.json"
    code = m.evalstep(cond, step)
    ret = r_out_retention(cond, step, gen_root=local / "gen")
    watch_path(cond, step).parent.mkdir(parents=True, exist_ok=True)
    watch_path(cond, step).write_text(json.dumps({"R_out_retention": ret, "host": os.uname().nodename,
                                                  "gen": str(local / "gen")}) + "\n")
    return code


def tloss(cond, step):
    import torch

    patch_loading()
    from ncond.generate_n import load
    from utils import dist_util
    from utils.model_util import create_gaussian_diffusion

    dist_util.setup_dist(0)
    t0 = time.time()
    args, model = load(str(model_path(cond, step)))
    model.eval()
    diffusion = create_gaussian_diffusion(args)
    cache = torch.load(OUT / "runs" / cond / "data.pt")
    dev = dist_util.dev()
    assert len(cache["points"]) == 3 * len(m.items()) and cache["n"][:3] == list(m.NS)
    result = {"model": str(model_path(cond, step)), "lr": LR, "branch_lr": BRANCH_LR, "micro": ml.MICRO,
              "fine_out_norm": branch_norms(model), "t": {}}
    for t in ml.T_ALL:
        acc, count = {"loss": 0.0, "L1_points": 0.0, "LPIPS": 0.0}, 0
        for n in m.NS:
            idx = [i for i, k in enumerate(cache["n"]) if k == n]
            for b, k in enumerate(range(0, len(idx), ml.MICRO)):
                part = idx[k:k + ml.MICRO]
                x0 = torch.stack([cache["points"][i] for i in part]).to(dev)
                images = torch.stack([cache["images"][i] for i in part]).float().permute(0, 3, 1, 2).to(dev)
                feats = torch.stack([cache["features"][cache["feature_index"][i]] for i in part]).to(dev)
                noise = torch.stack([m.noise_for(i // 3, n, t, x0.shape[1:]) for i in part]).to(dev)
                tt = torch.full((len(part),), t, dtype=torch.long, device=dev)
                torch.manual_seed(100_003 * t + 101 * n + b)  # the LPIPS augmentation, as memorize50_lr
                with torch.no_grad():
                    terms = diffusion.training_losses(model, x0, images, feats, tt, 0, 0, noise=noise)
                for key in acc:
                    acc[key] += float(terms[key].mean()) * len(part)
                count += len(part)
        result["t"][t] = {key: v / count for key, v in acc.items()}
    result["seconds"] = time.time() - t0
    tloss_path(cond, step).parent.mkdir(parents=True, exist_ok=True)
    tloss_path(cond, step).write_text(json.dumps(result, indent=1) + "\n")
    print(f"tloss {cond} {step}: {result['seconds']:.0f} s, fine_out norm {result['fine_out_norm']}", flush=True)
    return 0


# ---------------------------------------------------------------- watch (CPU)

def r_out_retention(cond, step, cache={}, gen_root=None):
    tss = __import__("teacher_stroke_spread")
    gen_root = gen_root or OUT / "gen"
    if "masks" not in cache:
        cache["masks"], cache["ref"] = tss.Masks(), {}
    out = {}
    for n in m.NS:
        s_sum = t_sum = 0.0
        for c, f in m.items():
            stem = Path(f).stem
            if (c, stem) not in cache["ref"]:
                cache["ref"][(c, stem)] = cache["masks"](c, stem)
            outline = {"outline": cache["ref"][(c, stem)]["outline"]}
            png = gen_root / cond / f"s{step}_g2.5" / c / stem / f"n{n}_s{m.SEED}_w5.png"
            key = ("t", c, stem, n)
            if key not in cache:
                tpng = m.trs.gen_dir("train", "teacher_V2") / c / stem / f"n{n}_s0_w5.png"
                cache[key] = m.element_recalls(outline, tpng)["outline"]
            s_sum += m.element_recalls(outline, png)["outline"]
            t_sum += cache[key]
        out[n] = s_sum / t_sum
    return out


def watch():
    """(where the session is) every 5 min: divergence of the loss, the outline retention vs step 0"""
    ret0 = {}
    seen = set()
    while True:
        active = False
        for cond in CONDS:
            if (OUT / f"stopped_{cond}.txt").exists():
                continue
            rows = []
            loss = OUT / "runs" / cond / "loss.csv"
            if loss.exists():
                rows = list(csv.DictReader(loss.open()))
            reason = ml.diverged(rows)
            for step in m.STEPS:
                if reason or (cond, step) in seen or not m.done_path(cond, step).exists():
                    continue
                if watch_path(cond, step).exists():  # written by evalstep (its images are local to its host)
                    ret = {int(k): v for k, v in json.loads(watch_path(cond, step).read_text())["R_out_retention"].items()}
                elif (OUT / "gen" / cond / f"s{step}_g2.5").exists():  # evaluated before 12/16 15:45, on /home
                    ret = r_out_retention(cond, step)
                else:
                    continue
                seen.add((cond, step))
                if step == 0:
                    ret0[cond] = ret
                log(f"{cond} {step}: R_out retention {ret}")
                if cond in ret0 and step:
                    reason = ml.outline_drop(ret0[cond], ret)
            if reason:
                stop_file(cond).write_text(reason + "\n")
                (OUT / f"stopped_{cond}.txt").write_text(time.strftime("%m-%d %H:%M:%S ") + reason + "\n")
                log(f"{cond}: STOP ({reason})")
                continue
            if (OUT / f"gpu_{cond}.txt").exists() or not m.done_path(cond, m.STEPS[-1]).exists():
                active = True
        if not active:
            log("watch: nothing left to watch")
            return 0
        time.sleep(300)


# ---------------------------------------------------------------- score (CPU)

def gen_retention(per_image, per_element, cond, step_filter=None):
    """{(step, n): {R_elem, R_out, eyes, nose}} retention of gen (guidance 2.5) over the teacher, same images"""
    rows = [r for r in csv.DictReader(per_image.open()) if r["cond"] == cond]
    out = {}
    teacher = {n: {k: np.mean([float(r[k]) for r in rows if r["kind"] == "teacher" and int(r["n"]) == n])
                   for k in ("R_elem", "R_out")} for n in m.NS}
    groups = {}
    for r in rows:
        if r["kind"] == "gen_g2.5":
            groups.setdefault((int(r["step"]), int(r["n"])), []).append(r)
    for key, rs in groups.items():
        out[key] = {k: np.mean([float(r[k]) for r in rs]) / teacher[key[1]][k] for k in ("R_elem", "R_out")}
    if per_element.exists():
        el = [r for r in csv.DictReader(per_element.open()) if r["cond"] == cond and r["element"] in ("eyes", "nose")]
        tmean = {}
        for r in el:
            if r["kind"] == "teacher":
                tmean.setdefault((int(r["n"]), r["element"]), []).append(float(r["recall"]))
        smean = {}
        for r in el:
            if r["kind"] == "gen_g2.5":
                smean.setdefault((int(r["step"]), int(r["n"]), r["element"]), []).append(float(r["recall"]))
        for (s, n, e), v in smean.items():
            if (s, n) in out and (n, e) in tmean:
                out[(s, n)][e] = np.mean(v) / np.mean(tmean[(n, e)])
    return out


def comparison():
    runs = [("(iii) 500 微調整 2e-5（枝なし）", gen_retention(OLD / "per_image.csv", OLD / "per_element.csv", "iii500")),
            *[(f"{c}（枝 1e-4、ほか 2e-5）", gen_retention(OUT / "per_image.csv", OUT / "per_element.csv", c))
              for c in CONDS]]
    steps = sorted({s for _, r in runs for s, _ in r})
    lines = ["## 生成の保持率の比較（guidance 2.5、精製なし）", "",
             "各セルは R_elem・外形・目・鼻の保持率（教師 V2 に対する、同じ 50 枚）。", ""]
    for n in m.NS:
        lines += [f"### n = {n}", "", "| run | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + " |",
                  "|---|" + "---|" * len(steps)]
        for name, r in runs:
            cells = []
            for s in steps:
                v = r.get((s, n))
                cells.append("" if v is None else "・".join(f"{v[k]:.2f}" if k in v else "-"
                                                           for k in ("R_elem", "R_out", "eyes", "nose")))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    norms = []
    for cond in CONDS:
        for s in m.STEPS:
            p = tloss_path(cond, s)
            if p.exists():
                v = json.loads(p.read_text())["fine_out_norm"]
                norms.append(f"| {cond} | {s // 1000}K | {np.mean(v):.4f} | {max(v):.4f} |")
    if norms:
        lines += ["## 枝の出力の Linear（fine_out）の重みのノルム（8 層の平均・最大）", "", "| cond | step | 平均 | 最大 |",
                  "|---|---|---|---|", *norms, ""]
    return lines


def tloss_report():
    lines = ["# 枝を足した微調整の、ノイズの時刻ごとの学習の損失", "",
             "tools/memorize50_fine.py tloss（memorize50_lr と同じ測り方）。比は最後 ÷ 0。", ""]
    for cond in CONDS:
        recs = {s: json.loads(tloss_path(cond, s).read_text()) for s in m.STEPS if tloss_path(cond, s).exists()}
        if not recs:
            continue
        steps = sorted(recs)
        per = {s: {int(t): v["loss"] for t, v in recs[s]["t"].items()} for s in steps}
        lines += [f"## {cond}", "", "| t | " + " | ".join(f"{s // 1000}K" for s in steps) +
                  f" | {steps[-1] // 1000}K ÷ 0 |", "|---|" + "---|" * (len(steps) + 1)]
        for t in ml.T_SHOW:
            lines.append(f"| {t} | " + " | ".join(f"{per[s][t]:.4f}" for s in steps) +
                         f" | {per[steps[-1]][t] / per[steps[0]][t]:.2f} |")
        bands = {s: ml.band_means(per[s]) for s in steps}
        for band in ml.BANDS:
            lines.append(f"| {band[0]}–{band[1]} | " + " | ".join(f"{bands[s][band]:.4f}" for s in steps) +
                         f" | {bands[steps[-1]][band] / bands[steps[0]][band]:.2f} |")
        lines.append("")
    (OUT / "report_tloss.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report_tloss.md")


def score(hosts=()):
    """on one host: the other hosts' local evaluations pulled into EVAL_LOCAL, the /home outputs linked, the score
    written there, then rsynced to OUT without the links"""
    global OUT
    home = OUT
    for host in hosts:
        le.pull(host, EVAL_LOCAL)
    local = le.mirror(home, EVAL_LOCAL)
    for sub in ("gen", "onestep", "done", "tloss", "watch"):
        le.link_missing(home, local, sub)
    OUT = m.OUT = local
    try:
        m.score()
        tloss_report()
        text = (OUT / "report.md").read_text()
        (OUT / "report.md").write_text(text + "\n" + "\n".join(comparison()) + "\n")
    finally:
        OUT = m.OUT = home
    le.publish(local, home)
    print(home / "report.md")
    return 0


def main():
    cmd, *args = sys.argv[1:]
    exclude = args[args.index("--exclude") + 1:] if "--exclude" in args else []
    args = args[:args.index("--exclude")] if "--exclude" in args else args
    if cmd == "prepare":
        return prepare(args[0])
    if cmd == "init":
        return init(args[0])
    if cmd == "check":
        return check()
    if cmd == "launch":
        return launch(args, exclude)
    if cmd == "queue":
        return queue(args, exclude)
    if cmd == "drive":
        return drive(args[0], args[args.index("--gpu") + 1])
    if cmd == "train":
        return train(args[0], args[1:])
    if cmd == "evalstep":
        return evalstep(args[0], int(args[1]))
    if cmd == "tloss":
        return tloss(args[0], int(args[1]))
    if cmd == "watch":
        return watch()
    if cmd == "score":
        return score(args)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
