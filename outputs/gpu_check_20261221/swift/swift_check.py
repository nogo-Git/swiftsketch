"""Short SwiftSketch check of one GPU after the 12/21 GPU swap (npalgpu01 / npalgpu06).

Run on the GPU's host:  CUDA_VISIBLE_DEVICES=<uuid> python swift_check.py run KEY
  torch     cuda visible, name, capability, a matmul in fp32 / fp16 against the CPU
  features  CLIP RN101 layer 4 (CLIPMidlleFeutures, as tools/swiftsketch_features.py: CLIP on CUDA is fp16)
            of IMAGES -> compared with the stored features of the npz
  gen       (iii) 500 (outputs/swiftsketch_runs_3000/cond_iii/final.json), guidance 2.5, 50 steps,
            fixseed(1000 + n) per n, n 16 and 32, with the stored features and with the features computed here
            (fp16); raw (before refinement) and refined points -> OUT/runs/KEY/gen.npz
  train     ncond.data_build_n + ncond.train_n from (iii) 500's weights on IMAGES (batch 8, 20 steps,
            seed 0, lr 2e-5, the flags of tools/memorize50.py otherwise) -> OUT/runs/KEY/train/loss.csv
Compare:  python swift_check.py compare REF_KEY KEY [KEY ...]  -> differences of the generated control points
          (px on the 512 frame) and of the training losses against REF_KEY.
Nothing outside OUT is written. Before gen and train the GPU is checked for other users (exit 3).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/takei/sketch/swiftsketch")
SS = REPO / "SwiftSketch"
OUT = REPO / "outputs/gpu_check_20261221/swift"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
ROOT = REPO / "outputs/swiftsketch_data/v2_teacher_3000_final"
SPEC = REPO / "outputs/swiftsketch_runs_3000/cond_iii/final.json"
# 4 of the 50 images of tools/memorize50.py (OUT/lists/mem50.txt), 4 classes
IMAGES = [("bird", "bird_1139.npz"), ("cat", None), ("dog", None), ("lion", None)]
NS = (16, 32)
GUIDANCE = 2.5


def images():
    rows = [l.split() for l in (REPO / "outputs/swiftsketch_eval/memorize50/lists/mem50.txt").read_text().splitlines()]
    out = []
    for c, f in IMAGES:
        out.append((c, f) if f else next((rc, rf) for rc, rf in rows if rc == c))
    return out


def other_users():
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    users = set()
    for line in q.splitlines():
        u, p = [x.strip() for x in line.split(",")]
        if u == uuid:
            who = subprocess.run(["ps", "-o", "user=", "-p", p], capture_output=True, text=True).stdout.strip()
            if who != os.environ.get("USER", "takei"):
                users.add(who or "?")
    return users


def run(key):
    import torch

    out = OUT / "runs" / key
    out.mkdir(parents=True, exist_ok=False)
    info = {"key": key, "host": os.uname().nodename, "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "start": time.strftime("%F %T"), "torch": torch.__version__, "cuda_build": torch.version.cuda}
    # ---- torch
    info["cuda_available"] = torch.cuda.is_available()
    if not info["cuda_available"]:
        (out / "info.json").write_text(json.dumps(info, indent=1))
        return 1
    info["name"] = torch.cuda.get_device_name(0)
    info["capability"] = list(torch.cuda.get_device_capability(0))
    info["arch_list"] = torch.cuda.get_arch_list()
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(512, 512, generator=g), torch.randn(512, 512, generator=g)
    try:
        ref = a @ b
        info["matmul_fp32_maxdiff"] = float((((a.cuda() @ b.cuda()).cpu()) - ref).abs().max())
        info["matmul_fp16_maxdiff"] = float((((a.cuda().half() @ b.cuda().half()).float().cpu()) - ref).abs().max())
        info["torch_ok"] = True
    except Exception as e:  # e.g. "no kernel image is available" (sm_120)
        info["torch_ok"] = False
        info["torch_error"] = str(e).splitlines()[0]
    (out / "info.json").write_text(json.dumps(info, indent=1))
    if not info["torch_ok"]:
        print(json.dumps(info, indent=1))
        return 1
    if other_users():
        print("YIELD other users", flush=True)
        return 3

    # ---- features (fp16) and generation
    sys.path.insert(0, str(SS))
    os.chdir(SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:  # a training loss only; sampling never calls it
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import model.image_features_models as models
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, Sampler
    from utils.fixseed import fixseed

    rows = images()
    entries = [sketch_utils.load_entry(str(ROOT / c / f)) for c, f in rows]
    stored = torch.stack([e[FEATURES_KEY] for e in entries]).float()
    t0 = time.time()
    fm = models.CLIPMidlleFeutures(torch.device("cuda"), 3).to("cuda")
    with torch.no_grad():
        computed = torch.cat([fm(sketch_utils.create_masked_image(e["image"], e["mask"])).float().cpu()
                              for e in entries]).reshape(stored.shape)
    info["clip_dtype"] = str(fm.clip_model.dtype)
    info["features_vs_stored_maxdiff"] = float((computed - stored).abs().max())
    info["features_vs_stored_meandiff"] = float((computed - stored).abs().mean())
    del fm
    spec = json.loads(SPEC.read_text())
    sampler = Sampler(spec["diffusion"], spec["refine"], GUIDANCE)
    res = {}
    for src, feats in (("stored", stored), ("computed", computed)):
        for n in NS:
            fixseed(1000 + n)
            with torch.no_grad():
                f = feats.cuda()
                raw = sampler(f, n, refine=False)
                t = torch.zeros(f.shape[0], dtype=torch.long, device=f.device)
                ref = sampler.refine(x=raw, timesteps=t, image_features=f)
            px = lambda p: (sketch_utils.denormalize_points(p.float().cpu(), sampler.args.scaling_factor,
                                                             sampler.args.canvas_width) * 512 / sampler.args.canvas_width)
            res[f"{src}_n{n}_raw"] = px(raw).numpy()
            res[f"{src}_n{n}_refined"] = px(ref).numpy()
    res["features_computed"] = computed.numpy()
    np.savez(out / "gen.npz", **res)
    info["gen_seconds"] = round(time.time() - t0, 1)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    del sampler
    torch.cuda.empty_cache()

    # ---- training
    if other_users():
        print("YIELD other users", flush=True)
        return 3
    tr = out / "train"
    (tr).mkdir()
    lst = out / "list.txt"
    lst.write_text("".join(f"{c} {f}\n" for c, f in rows) * 2)  # 8 rows -> one batch of 8
    flags = ["--save_dir", str(tr), "--list", str(lst), "--data_root", str(ROOT),
             "--keys", "svg_16s", "svg_24s", "svg_32s", "--sort_by", "contour_and_attn", "--micro_batch", "8",
             "--batch_size", "8", "--save_interval", "100000", "--keep_last", "0", "--yield_every", "5",
             "--loss_every", "1", "--n_values", "16", "24", "32", "--lr", "2e-5", "--seed", "0",
             "--init_checkpoint", spec["diffusion"], "--num_steps", "20"]
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    t0 = time.time()
    for mod in ("ncond.data_build_n", "ncond.train_n"):
        p = subprocess.run([PY, "-m", mod, *flags], cwd=SS, env=env, capture_output=True, text=True)
        (tr / f"{mod.split('.')[-1]}.log").write_text(p.stdout + p.stderr)
        if p.returncode:
            info[f"{mod}_returncode"] = p.returncode
            info["train_ok"] = False
            break
    else:
        info["train_ok"] = (tr / "model000000020.pt").exists()
    info["train_seconds"] = round(time.time() - t0, 1)
    info["end"] = time.strftime("%F %T")
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return 0


def compare(ref_key, keys):
    import csv
    import torch

    def load(k):
        d = OUT / "runs" / k
        info = json.loads((d / "info.json").read_text())
        gen = dict(np.load(d / "gen.npz")) if (d / "gen.npz").exists() else {}
        loss = {}
        if (d / "train/loss.csv").exists():
            loss = {int(r["step"]): float(r["loss"]) for r in csv.DictReader((d / "train/loss.csv").open())}
        w = d / "train/model000000020.pt"
        return info, gen, loss, w

    rinfo, rgen, rloss, rw = load(ref_key)
    rsd = torch.load(rw, map_location="cpu") if rw.exists() else None
    rsd = rsd.get("model", rsd) if isinstance(rsd, dict) else rsd
    lines = [f"基準: {ref_key}（{rinfo.get('name')}）",
             "| 対象 | GPU | torch | 生成 max / mean (px) | 精製後 max / mean (px) | 特徴の差 (vs 保存値) | 学習 損失の差 max | 学習後の重みの差 max |",
             "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        info, gen, loss, w = load(k)
        if not gen:
            lines.append(f"| {k} | {info.get('name')} | {'○' if info.get('torch_ok') else '× ' + info.get('torch_error', '')} | - | - | - | - | - |")
            continue
        def diff(kind):
            d = np.concatenate([np.abs(gen[x] - rgen[x]).ravel() for x in gen if x.endswith(kind)])
            return f"{d.max():.3g} / {d.mean():.3g}"
        ld = max((abs(loss[s] - rloss[s]) for s in loss if s in rloss), default=float("nan"))
        wd = float("nan")
        if w.exists() and rsd is not None:
            sd = torch.load(w, map_location="cpu")
            sd = sd.get("model", sd) if isinstance(sd, dict) else sd
            wd = max(float((sd[p].float() - rsd[p].float()).abs().max()) for p in rsd if torch.is_tensor(rsd[p]))
        lines.append(f"| {k} | {info['name'].replace('NVIDIA ', '')} | ○ | {diff('_raw')} | {diff('_refined')} | "
                     f"{info['features_vs_stored_maxdiff']:.3g} | {ld:.3g} | {wd:.3g} |")
    text = "\n".join(lines) + "\n"
    print(text)
    return text


if __name__ == "__main__":
    if sys.argv[1] == "run":
        sys.exit(run(sys.argv[2]))
    if sys.argv[1] == "compare":
        (OUT / f"compare_{sys.argv[2]}.md").write_text(compare(sys.argv[2], sys.argv[3:]))
