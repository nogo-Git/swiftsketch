"""Train with the eye zoom: does training on warped images bring the strokes onto the eye contours too? (GPU; the
user's request of 12/21.)

prep (CPU)      for the 3,000 training images of (iii) (outputs/swiftsketch_data/lists/v2_3000_final.txt, the order
                of its training cache): the eye components of the SAM 3 eye mask of the image's optimization run
                (as tools/eye_zoom.py on opt120: tools/eye_size.eye_mask, eye_zoom.components) -> OUT/train_eyes.json
                (per image: [] if no eye element or mask); the masked input image (create_masked_image of the npz,
                as tools/swiftsketch_features.py) -> OUT/masked_3000.npy (uint8, 3000 x 512 x 512 x 3), per image
                parts OUT/masked/<i>.npy first (resumable), then joined
Training (SwiftSketch/ncond/train_zoom.py; ncond.train_n with the eye zoom on the fly)
    Z   each sample with probability 0.5 (and eyes): s ~ U(1.5, 3), the zoom of eye_zoom about its eye centres on
        the input image (GPU, the 512 masked image, bilinear, then CLIP RN101 layer 3 as the stored features) and on
        the teacher strokes (each stroke: 64 points warped forward, a cubic fit, eye_zoom_v2.forward_fit), the
        target image rendered again
    C   the same, probability 0 (the same batches, timesteps and noise: the zoom draws from its own numpy
        generator)
    from (iii) 500 (cond_iii/milestones/model000010000.pt), lr 2e-5, batch 32 (micro 16), svg_16s / 24s / 32s,
    the (iii) training cache (data.pt, linked), 10K steps, checkpoints every 1,000 (all kept: 5K and 10K used)
Evaluation (GPU then CPU), opt120, n = 16, 24, 32, seed 0, guidance 2.5, 50 steps, no refinement:
    models Z5K, Z10K, C5K, C10K and base ((iii) 500 itself, the same pipeline on a GPU)
    conds  x1 (the stored features) and eye2 (eye_zoom's warps at s = 2, the image warped on the GPU as in
           training, its features computed there; the strokes moved back with eye_zoom_v2.inverse_dense)
    -> OUT/gen/<model>/<cond>/<class>/<stem>/n<N>{.svg,.png,_w5.png}; scores as eye_zoom (OUT/scores.csv)

    prep | featcheck | roundtrip_check | sched (the scheduler loop) | train RUN --gpu UUID | evalgen MODEL --gpu
    UUID | score | report
OUT = outputs/swiftsketch_eval/eye_zoom_train.
"""

import csv
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_zoom as ez  # noqa: E402
import eye_zoom_v2 as ez2  # noqa: E402
import train_refine_stages as trs  # noqa: E402

OUT = trs.EV / "eye_zoom_train"
REPO = trs.REPO
FULL = trs.D / "lists/v2_3000_final.txt"
ROOT = trs.D / "v2_teacher_3000_final"
R3 = REPO / "outputs/swiftsketch_runs_3000"
INIT = R3 / "cond_iii/milestones/model000010000.pt"
CACHE_3000 = R3 / "cond_iii/diffusion/data.pt"
PASS = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261221.txt"
EXCLUDE_HOSTS = {"npalgpu06", "npalgpu03"}  # 06: down (the user, 12/21); 03: handed to other lab members 11/15
MAX_GPUS = 10
RUNS = {"Z": 0.5, "C": 0.0}
TOTAL = 10000
EVAL_STEPS = (5000, 10000)
MODELS = ("base", "Z5000", "Z10000", "C5000", "C10000")
CONDS = ("x1", "eye2")
NS = (16, 24, 32)
BATCH = 24
GUIDANCE = 2.5
TRAIN_FLAGS = ["--keys", "svg_16s", "svg_24s", "svg_32s", "--sort_by", "contour_and_attn", "--micro_batch", "16",
               "--batch_size", "32", "--save_interval", "1000", "--keep_last", "0", "--yield_every", "50",
               "--loss_every", "50", "--n_values", "16", "24", "32", "--lr", "2e-5"]


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def train_rows():
    return trs.rows_of(FULL)


# ---------------------------------------------------------------- prep (CPU)

def prep_job(job):
    import eye_size

    i, c, f = job
    part = OUT / "masked" / f"{i:04d}.npy"
    epath = OUT / "eyes" / f"{i:04d}.json"
    if part.exists() and epath.exists():
        return 0
    stem = Path(f).stem
    sys.path.insert(0, str(trs.SS))
    import utils.sketch_utils as su

    entry = su.load_entry(str(ROOT / c / f))
    masked = np.asarray(su.create_masked_image(entry["image"], entry["mask"]), dtype=np.uint8)
    try:
        name, eye = eye_size.eye_mask("train", c, stem)
    except Exception as e:  # no run / masks: recorded, the image is used without the zoom
        name, eye, err = None, None, repr(e)
    else:
        err = ""
    comps = ez.components(eye) if eye is not None and eye.any() else []
    part.parent.mkdir(parents=True, exist_ok=True)
    epath.parent.mkdir(parents=True, exist_ok=True)
    np.save(part.with_suffix(".tmp.npy"), masked)
    os.replace(part.with_suffix(".tmp.npy"), part)
    epath.write_text(json.dumps({"i": i, "class": c, "file": f, "eye_name": name, "eye": comps, "error": err}))
    return 1


def prep():
    ez.host_ok()
    rows = train_rows()
    jobs = [(i, c, f) for i, (c, f) in enumerate(rows)]
    with Pool(int(os.environ.get("EZT_WORKERS", "8"))) as pool:
        new = sum(pool.imap_unordered(prep_job, jobs, chunksize=4))
    print(f"prep: {new} new", flush=True)
    eyes = [json.loads((OUT / "eyes" / f"{i:04d}.json").read_text()) for i in range(len(rows))]
    (OUT / "train_eyes.json").write_text(json.dumps(eyes))
    big = np.lib.format.open_memmap(OUT / "masked_3000.tmp.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(rows), 512, 512, 3))
    for i in range(len(rows)):
        big[i] = np.load(OUT / "masked" / f"{i:04d}.npy")
    big.flush()
    del big
    os.replace(OUT / "masked_3000.tmp.npy", OUT / "masked_3000.npy")
    summary = {"images": len(rows), "with_eyes": sum(bool(e["eye"]) for e in eyes),
               "errors": sum(bool(e["error"]) for e in eyes),
               "per_class_with_eyes": {c: sum(bool(e["eye"]) for e in eyes if e["class"] == c) for c in trs.CLASSES}}
    (OUT / "prep_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return 0


# ---------------------------------------------------------------- GPUs and the scheduler

def passed():
    out = {}
    for line in PASS.read_text().splitlines():
        host, uuid, _name = line.split()[:3]
        if host not in EXCLUDE_HOSTS:
            out[uuid] = host
    return out


def gpu_state():
    """{uuid: (host, free, total GB)} of the passed GPUs: free = no compute process and < 1 GB used"""
    out = {}
    ok = passed()
    for host in sorted(set(ok.values())):
        q = ("nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader,nounits; echo ==; "
             "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
        try:
            text = subprocess.run(["ssh", "-o", "ConnectTimeout=8", host, q], capture_output=True, text=True,
                                  timeout=40).stdout
        except subprocess.TimeoutExpired:
            continue
        if "==" not in text:
            continue
        gpus, apps = text.split("==")
        busy = {a.strip() for a in apps.split()}
        for line in gpus.strip().splitlines():
            uuid, mem, total = [x.strip() for x in line.split(",")]
            if uuid in ok:
                out[uuid] = (host, uuid not in busy and int(mem) < 1000, int(total) / 1024)
    return out


def other_users(uuid):
    sys.path.insert(0, str(trs.SS))
    from ncond.train_n import other_users as ou

    return ou(uuid)


def state_dir():
    d = OUT / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


def jobs():
    out = [("train", r) for r in RUNS] + [("eval", m) for m in MODELS]
    return out


def done(kind, name):
    return (state_dir() / f"{kind}_{name}.done").exists()


def alive(kind, name):
    """the job's heartbeat (written every minute while it runs) is younger than 10 min"""
    p = state_dir() / f"{kind}_{name}.running"
    return p.exists() and time.time() - p.stat().st_mtime < 600


def ready(kind, name):
    if kind == "train":
        return True
    if name == "base":
        return True
    run, step = name[0], int(name[1:])
    return (OUT / "runs" / run / f"model{step:09d}.pt").exists() and \
        (done("train", run) or (OUT / "runs" / run / f"model{step + 1000:09d}.pt").exists())


def launch(kind, name, host, uuid):
    logf = OUT / "logs" / f"{kind}_{name}.log"
    (state_dir() / f"{kind}_{name}.running").write_text(f"{host} {uuid} launched {time.strftime('%F %T')}\n")
    cmd = (f"cd {REPO} && setsid -f nohup {trs.PY} tools/eye_zoom_train.py {kind} {name} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"launch {kind} {name} on {host} {uuid}")


def sched():
    """every 5 min: start the jobs that are ready, not done and not running on free passed GPUs (at most MAX_GPUS
    of ours); the jobs yield by themselves (another user on their GPU: finish the current unit, exit 3)"""
    while True:
        todo = [(k, n) for k, n in jobs() if not done(k, n)]
        if not todo:
            log("all jobs done")
            if not (OUT / "scores.csv").exists():
                subprocess.run([trs.PY, str(Path(__file__).resolve()), "score"], cwd=REPO,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
                subprocess.run([trs.PY, str(Path(__file__).resolve()), "report"], cwd=REPO)
            return 0
        running = [(k, n) for k, n in todo if alive(k, n)]
        ours = {(state_dir() / f"{k}_{n}.running").read_text().split()[1] for k, n in running}
        state = gpu_state()
        free = sorted([(-t, h, u) for u, (h, f, t) in state.items() if f and u not in ours])  # the largest first
        for k, n in todo:
            if alive(k, n) or not ready(k, n):
                continue
            # training needs >= 40 GB (out of memory on a 24 GB A5000 in the smoke test); evaluation takes the smallest
            pool = [x for x in free if -x[0] >= 40] if k == "train" else sorted(free, reverse=True)
            if not pool or len(ours) >= MAX_GPUS:
                continue
            pick = pool[0]
            free.remove(pick)
            _, host, uuid = pick
            launch(k, n, host, uuid)
            ours.add(uuid)
        log(f"scan: running {running}; free {len(free)}")
        time.sleep(300)


# ---------------------------------------------------------------- training job

def heartbeat(kind, name, uuid):
    (state_dir() / f"{kind}_{name}.running").write_text(f"{os.uname().nodename} {uuid} {time.strftime('%F %T')}\n")


def train(run, uuid):
    import shutil

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4"}
    save = OUT / "runs" / run
    save.mkdir(parents=True, exist_ok=True)
    if not (save / "data.pt").exists():
        os.symlink(CACHE_3000, save / "data.pt")
    local = Path("/tmp/takei_eye_zoom_train/masked_3000.npy")
    src = OUT / "masked_3000.npy"
    if not local.exists() or local.stat().st_size != src.stat().st_size:
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local.with_suffix(".tmp"))
        os.replace(local.with_suffix(".tmp"), local)
    cmd = [trs.PY, "-m", "ncond.train_zoom", "--save_dir", str(save), "--list", str(FULL), "--data_root", str(ROOT),
           *TRAIN_FLAGS, "--init_checkpoint", str(INIT), "--num_steps", str(TOTAL),
           "--zoom_prob", str(RUNS[run]), "--zoom_min", "1.5", "--zoom_max", "3.0",
           "--eyes", str(OUT / "train_eyes.json"), "--masked", str(local)]
    log(f"train {run} on {os.uname().nodename} {uuid}")
    p = subprocess.Popen(cmd, cwd=trs.SS, env=env)
    while p.poll() is None:
        heartbeat("train", run, uuid)
        time.sleep(60)
    log(f"train {run} exited {p.returncode}")
    if p.returncode == 0 and (save / f"model{TOTAL:09d}.pt").exists():
        (state_dir() / f"train_{run}.done").write_text(time.strftime("%F %T\n"))
    (state_dir() / f"train_{run}.running").unlink(missing_ok=True)
    return p.returncode


# ---------------------------------------------------------------- evaluation job (GPU)

def model_path(name):
    return INIT if name == "base" else OUT / "runs" / name[0] / f"model{int(name[1:]):09d}.pt"


def evaljob(name, uuid):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import threading

    import torch

    stop = threading.Event()

    def beat():
        while not stop.is_set():
            heartbeat("eval", name, uuid)
            stop.wait(60)

    threading.Thread(target=beat, daemon=True).start()
    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import model.image_features_models as models
    import utils.sketch_utils as su
    from ncond.generate_n import Sampler, write_sketch
    from ncond.train_zoom import warp_image_gpu
    from PIL import Image
    from swiftsketch_final_eval import redraw
    from utils.fixseed import fixseed

    dev = dist_util.dev()
    rows = trs.items("heldout")
    stems = [(c, Path(f).stem) for c, f in rows]
    entries = [su.load_entry(str(trs.data_root("heldout") / c / f)) for c, f in rows]
    stored = [e[ez.FEATURES_KEY] for e in entries]
    infos = [json.loads((ez.OUT / "warps" / c / f"{s}.json").read_text()) for c, s in stems]
    net = models.CLIPMidlleFeutures(dev, 3).to(dev)
    feats = {"x1": stored, "eye2": []}
    check = []
    for e, info, st in zip(entries, infos, stored):
        masked = np.asarray(su.create_masked_image(e["image"], e["mask"]), dtype=np.uint8)
        with torch.no_grad():
            f0 = net(Image.fromarray(masked)).float().cpu()
            check.append(float((f0 - st).abs().max()))
            w = ez.warp_of(info, "eye2")
            wimg = warp_image_gpu(torch.from_numpy(masked).to(dev), w).cpu().numpy()
            feats["eye2"].append(net(Image.fromarray(wimg)).float().cpu())
    (OUT / "featcheck").mkdir(parents=True, exist_ok=True)
    (OUT / "featcheck" / f"opt120_{name}.json").write_text(json.dumps(
        {"max_abs_diff_unwarped_vs_stored": max(check), "mean_of_max": float(np.mean(check)),
         "host": os.uname().nodename, "gpu": uuid}))
    sampler = Sampler(str(model_path(name)), "", GUIDANCE)
    args = sampler.args
    for cond in CONDS:
        for n in NS:
            gdir = OUT / "gen" / name / cond
            if all((gdir / c / s / f"n{n}_w5.png").exists() for c, s in stems):
                continue
            if other_users(uuid):
                log(f"eval {name}: another user on {uuid}; yield before {cond} n={n}")
                stop.set()
                (state_dir() / f"eval_{name}.running").unlink(missing_ok=True)
                return 3
            fixseed(trs.SEED * 1000 + n)
            for k in range(0, len(rows), BATCH):
                f = torch.stack([torch.as_tensor(x) for x in feats[cond][k:k + BATCH]]).to(dev)
                with torch.no_grad():
                    scale = torch.ones(f.shape[0], device=dev) * GUIDANCE
                    pts = sampler.diffusion.p_sample_loop(sampler.model, (f.shape[0], n, 4, 2), noise=None,
                                                          clip_denoised=False, image_features=f, scale=scale,
                                                          progress=False, device=dev).cpu()
                for j, p in enumerate(pts):
                    c, s = stems[k + j]
                    if cond == "eye2":
                        w = ez.warp_of(infos[k + j], "eye2")
                        pix = su.denormalize_points(p[None].double(), args.scaling_factor, args.canvas_width)[0].numpy()
                        sc = ez.CANVAS / args.canvas_width
                        back = np.stack([ez2.inverse_dense(stroke * sc, w) / sc for stroke in pix])
                        p = ez.to_norm(torch.from_numpy(back).float(), args)
                    write_sketch(p, args, gdir / c / s / f"n{n}.svg")
            redraw(gdir, rows, f"n{n}")
            log(f"eval {name} {cond} n={n}")
    stop.set()
    (state_dir() / f"eval_{name}.done").write_text(time.strftime("%F %T\n"))
    (state_dir() / f"eval_{name}.running").unlink(missing_ok=True)
    return 0


# ---------------------------------------------------------------- score and report (CPU)

def score(workers=8):
    import data_scale as ds

    os.chdir(REPO)
    keys = [(m, c, OUT / "gen" / m / c) for m in MODELS for c in CONDS]
    jobs_ = []
    for m, cond, d in keys:
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                jobs_.append(((f"{m}|{cond}", "raw"), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"),
                                                     str(d / c / s / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(ez.measure_job, jobs_, chunksize=8))
    f4s = {}
    for r in rows:
        key = (r["cond"], int(r["n"]))
        if key not in f4s:
            m, cond = r["cond"].split("|")
            f4s[key] = ez.f4(OUT / "gen" / m / cond, r["n"])
        r["F4"] = f4s[key].get(r["sample"], "")
    ds.write_rows(OUT / "scores.csv", rows)
    print(f"{len(rows)} rows", flush=True)
    return 0


def report():
    import data_scale as ds

    infos = {Path(p).stem: json.loads(Path(p).read_text()) for p in (ez.OUT / "warps").glob("*/*.json")}
    with_eyes = {s for s, i in infos.items() if i["eye"]}
    teacher = ez.teacher_rows()
    rows = list(csv.DictReader((OUT / "scores.csv").open(newline="")))
    old1 = [r for r in csv.DictReader((ez.OUT / "scores.csv").open(newline="")) if r["cond"] == "x1" and r["kind"] == "raw"]
    old2 = [r for r in csv.DictReader((ez2.OUT / "scores.csv").open(newline="")) if r["cond"] == "eye2" and r["kind"] == "raw"]
    names = {"base": "(iii) 500（GPU）", "Z5000": "Z 5K", "Z10000": "Z 10K", "C5000": "C 5K", "C10000": "C 10K"}
    table = []
    md = []
    for cond, title in (("x1", "×1（変形なし）"), ("eye2", "目 ×2（64 点で逆変換）")):
        md += [f"## {title}", "", "| モデル | 目の本数比 | 目 ≥ 1 | eyes | R_elem | R_out | F4 |", "|---|---|---|---|---|---|---|"]
        ref = old1 if cond == "x1" else old2
        e = ez.summary_of([r for r in ref if r["sample"] in with_eyes], teacher)
        md.append(f"| (iii) 500（eye_zoom_v2、CPU） | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                  f"{e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
        table.append({"cond": cond, "model": "base_cpu", **e})
        for m in MODELS:
            sel = [r for r in rows if r["cond"] == f"{m}|{cond}" and r["sample"] in with_eyes]
            if not sel:
                continue
            e = ez.summary_of(sel, teacher)
            table.append({"cond": cond, "model": m, **e})
            md.append(f"| {names[m]} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                      f"{e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
        md += ["", f"教師の目 ≥ 1 は {e['eye1_teacher']:.2f}。", ""]
    ds.write_rows(OUT / "table.csv", table)
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    print(OUT / "report_tables.md")
    return 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd in ("train", "eval"):
        uuid = sys.argv[sys.argv.index("--gpu") + 1]
        sys.exit(train(sys.argv[2], uuid) if cmd == "train" else evaljob(sys.argv[2], uuid))
    sys.exit({"prep": prep, "sched": sched, "score": score, "report": report}[cmd]())
