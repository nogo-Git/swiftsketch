"""Are the eyes and nose lost because 3,000 images are not learned (capacity / amount of training)? The 50-image
test of tools/memorize50.py with more training images (the user's request of 12/17).

Images (select): nested lists of the 3,000 training images of (iii) (outputs/swiftsketch_data/lists/
v2_3000_final.txt, 500 per class), equal per class, each holding the smaller ones:
    50     memorize50's lists/mem50.txt (existing runs: memorize50/runs/iii500, read only)
    200    train_refine_stages' train120 (it holds mem50) + 80 more (13 or 14 per class)
    800    200 + 600 (100 per class)
    3000   all (the training cache of (iii): outputs/swiftsketch_runs_3000/cond_iii/diffusion/data.pt, linked)
    the added images: random.Random(SELECT_SEED) .sample of the class's sorted remaining names
Training (as memorize50: ncond.train_n, (iii) 500's milestones/model000010000.pt with a new optimizer, lr 2e-5,
batch 32 (micro 16), svg_16s / 24s / 32s, sort_by contour_and_attn, yield to other users every 50 steps)
    B<size>   10,000 steps
    A<size>   the passes per image of 50 x 10K: 10K x size / 50 steps for A200 (40K); A800 and A3000 capped at
              40K (the user's decision of 12/17). With a constant lr and the same seed, A up to 10K is B: the B
              runs are not started (NOT_STARTED)
    saves every 1,000 on the host's disk (LOCAL, keep the last 2); the planned save points (EVAL_STEPS) are
    copied to OUT/runs/<run>/, loss.csv every 5 min; a yield moves the local dir to the next host (rsync)
Evaluation at the save points (evalstep, on the run's GPU, then its CPU) and of
    base      step 0, (iii) 500 itself (shared by all runs)
    n50       memorize50/runs/iii500 at 2K, 5K, 10K
  gen: the run's training images up to 120 (mem50 for n50, train120 otherwise; mem50 is part of train120) and
  opt120, n = 16, 24, 32, seed 0 (fixseed(n) per set and n, list order, batches of 24), guidance 2.5, 50 steps,
  no refinement -> LOCAL/eval/<run>/s<step>/<set>/<class>/<stem>/n<n>{.svg,_w5.png} (the user's request of 12/16:
  images on the host's disk; publish rsyncs them to OUT/gen at the end)
  score (CPU) per image and n -> OUT/scores/<run>_s<step>.csv: R_elem at 4 and 12 px, eyes and nose at 4 px
  (tools/tolerance_strokes.recalls_at), and the strokes assigned to eyes / nose (tools/teacher_stroke_spread's
  assignment, tools/tolerance_strokes.SetMasks); the teacher V2's the same -> OUT/scores/teacher.csv
report: per run and step, on its training images and on opt120 (and on mem50 for every run): retention (mean
  student / mean teacher, the same images and n) of R_elem 4 / 12 px, eyes, nose; the stroke ratio (mean k / mean
  teacher k, images where the element is measured); the share of images with >= 1 eyes stroke; the loss of
  loss.csv (mean of the 500 steps up to the save point).

    select | check | launch RUN... | queue RUN... | drive RUN --gpu UUID | evalstep RUN STEP | teacher
    report | publish HOST...
OUT = outputs/swiftsketch_eval/data_scale.
"""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memorize50 as m  # noqa: E402
import run_lock  # noqa: E402
import tolerance_strokes as ts  # noqa: E402

trs = m.trs
OUT = Path(os.environ.get("DS_OUT", trs.EV / "data_scale"))
LOCAL = Path(os.environ.get("DS_LOCAL", "/tmp/takei_data_scale"))
SCRIPT = Path(__file__).resolve()
SELECT_SEED = 20261217
FULL = trs.D / "lists/v2_3000_final.txt"
ROOT = trs.D / "v2_teacher_3000_final"
INIT = m.R3 / "cond_iii/milestones/model000010000.pt"
CACHE_3000 = m.R3 / "cond_iii/diffusion/data.pt"
MEM = trs.EV / "memorize50"
SIZES = (50, 200, 800, 3000)
CLASSES = trs.CLASSES
FLAGS = [f for f in m.TRAIN_FLAGS]
FLAGS[FLAGS.index("--keep_last") + 1] = "2"
assert FLAGS[FLAGS.index("--lr") + 1] == "2e-5"
RUNS = {"B200": (200, 10000), "B800": (800, 10000), "B3000": (3000, 10000), "A200": (200, 40000),
        "A800": (800, 40000), "A3000": (3000, 40000)}
# the user's decision of 12/17: A800 and A3000 stop at 40K (not the 160K / 600K of the same passes per image);
# the learning rate is constant (lr_anneal_steps 0) and the batch order depends on the seed only, so the A runs up
# to 10K are the B runs: B200, B800 and B3000 are not started
NOT_STARTED = {"B200": "A200 to 10K", "B800": "A800 to 10K", "B3000": "A3000 to 10K"}
EVAL_STEPS = {"B": (2000, 5000, 10000), "A": (5000, 10000, 20000, 40000)}
EVAL_ONLY = {"base": (0,), "n50": (2000, 5000, 10000)}
NS = (16, 24, 32)
GUIDANCE = 2.5
BATCH = 24
TOLS = (4, 12)
FOCUS = ("eyes", "nose")
log = m.log


# ---------------------------------------------------------------- lists

def rows_of(path):
    return [tuple(r) for r in trs.rows_of(path)]


def list_path(size):
    return MEM / "lists/mem50.txt" if size == 50 else OUT / "lists" / f"train{size}.txt"


def nested(full, base, size, seed=SELECT_SEED):
    """base + names drawn per class from full (sorted, minus base) so that each class has size / 6 (the remainder
    to the classes drawn first by the seed); keeps the order: base, then the new ones by class"""
    per = {c: [r for r in full if r[0] == c] for c in CLASSES}
    have = {c: sum(r[0] == c for r in base) for c in CLASSES}
    rng = random.Random(f"{seed}-{size}")
    extra_classes = rng.sample(sorted(CLASSES), size % len(CLASSES))
    out = list(base)
    for c in CLASSES:
        want = size // len(CLASSES) + (c in extra_classes) - have[c]
        if want < 0:
            raise ValueError(f"{c}: base has {have[c]} > {size // len(CLASSES)}")
        rest = sorted(set(per[c]) - set(base))
        out += sorted(rng.sample(rest, want))
    return out


def select():
    full = rows_of(FULL)
    t120 = rows_of(trs.OUT / "lists/train120.txt")
    mem50 = rows_of(MEM / "lists/mem50.txt")
    assert set(mem50) <= set(t120) <= set(full)
    (OUT / "lists").mkdir(parents=True, exist_ok=True)
    prev = t120
    for size in (200, 800):
        rows = nested(full, prev, size)
        assert len(rows) == len(set(rows)) == size and set(prev) <= set(rows)
        path = list_path(size)
        if path.exists() and rows_of(path) != rows:
            raise SystemExit(f"{path} exists with other rows")
        path.write_text("".join(f"{c} {f}\n" for c, f in rows))
        prev = rows
    if not list_path(3000).exists():
        shutil.copy(FULL, list_path(3000))
    for size in SIZES:
        rows = rows_of(list_path(size))
        print(size, len(rows), {c: sum(r[0] == c for r in rows) for c in CLASSES})
    return 0


# ---------------------------------------------------------------- runs

def size_of(run):
    return 50 if run == "n50" else RUNS[run][0]


def steps_of(run):
    if run in EVAL_ONLY:
        return EVAL_ONLY[run]
    return tuple(s for s in EVAL_STEPS[run[0]] if s <= RUNS[run][1])


def train_set(run):
    """the run's training images evaluated: mem50 for 50, train120 otherwise (both inside the run's list)"""
    return "mem50" if run == "n50" else "train120"


def eval_rows(name):
    if name == "mem50":
        return rows_of(MEM / "lists/mem50.txt")
    if name == "train120":
        return rows_of(trs.OUT / "lists/train120.txt")
    return rows_of(trs.HELDOUT_LIST)


def ref_set(name):
    return "heldout" if name == "opt120" else "train"


def run_dir(run):
    return OUT / "runs" / run


def local_dir(run):
    return LOCAL / "runs" / run


def model_path(run, step):
    if step == 0:
        return INIT
    if run == "n50":
        return MEM / "runs/iii500" / f"model{step:09d}.pt"
    return run_dir(run) / f"model{step:09d}.pt"


def done_path(run, step):
    return OUT / "done" / f"{run}_s{step}.json"


def failed_path(run, step):
    return OUT / "done" / f"{run}_s{step}.failed"


def score_path(run, step):
    return OUT / "scores" / f"{run}_s{step}.csv"


def data_flags(run):
    size, total = RUNS[run]
    return ["--save_dir", str(local_dir(run)), "--list", str(list_path(size)), "--data_root", str(ROOT), *FLAGS,
            "--init_checkpoint", str(INIT), "--num_steps", str(total), "--cache_path_dir", str(run_dir(run))]


def prepare(run, env):
    """OUT/runs/<run>/data.pt: the (iii) cache for 3000 (linked), else ncond.data_build_n"""
    d = run_dir(run)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "data.pt").exists():
        return
    if size_of(run) == 3000:
        (d / "data.pt").symlink_to(CACHE_3000)
        return
    flags = data_flags(run)
    flags[flags.index("--save_dir") + 1] = str(d)
    subprocess.run([trs.PY, "-m", "ncond.data_build_n", *flags], cwd=trs.SS, env=env, check=True)


def ckpt_steps(d):
    return sorted(int(p.stem[5:]) for p in Path(d).glob("model*.pt") if p.stem[5:].isdigit())


def copy_atomic(src, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def sync_home(run, last_loss={}, every=300):
    loc, home = local_dir(run), run_dir(run)
    copied = []
    if (loc / "args.json").exists() and not (home / "args.json").exists():
        copy_atomic(loc / "args.json", home / "args.json")
    now = time.time()
    for s in steps_of(run):
        src, opt, dst = loc / f"model{s:09d}.pt", loc / f"opt{s:09d}.pt", home / f"model{s:09d}.pt"
        if src.exists() and opt.exists() and not dst.exists() and \
                now - max(src.stat().st_mtime, opt.stat().st_mtime) > 30:
            copy_atomic(src, dst)
            copied.append(s)
    if (loc / "loss.csv").exists() and now - last_loss.get(run, 0.0) > every:
        copy_atomic(loc / "loss.csv", home / "loss.csv")
        last_loss[run] = now
    return copied


# ---------------------------------------------------------------- GPUs and drivers

def gpu_file(run):
    return OUT / f"gpu_{run}.txt"


def running_gpus():
    return {p.read_text().split()[1] for p in OUT.glob("gpu_*.txt")}


def start_driver(run, host, uuid):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    gpu_file(run).write_text(f"{host} {uuid}\n")
    logf = OUT / "logs" / f"drive_{run}.log"
    cmd = f"cd {m.REPO} && setsid -f nohup {trs.PY} {SCRIPT} drive {run} --gpu {uuid} >> {logf} 2>&1 < /dev/null"
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"{run}: driver on {host} {uuid}")


def queue(runs, limit=10):
    """(where the session is) start each run's driver when a passed A6000 is free; every 5 min; at most limit"""
    waiting = [r for r in runs if not gpu_file(r).exists() and not (OUT / f"finished_{r}.txt").exists()]
    while waiting:
        free = m.free_gpus(exclude=running_gpus())
        if free and len(running_gpus()) < limit:
            start_driver(waiting[0], *free[0])
            waiting = waiting[1:]
            time.sleep(20)
            continue
        time.sleep(300)
    log("queue: all started")
    return 0


def jobs(run):
    return [s for s in steps_of(run) if model_path(run, s).exists() and not done_path(run, s).exists()
            and not failed_path(run, s).exists()]


def drive(run, uuid):
    ok, lock = run_lock.acquire(OUT / "locks", run, f"drive {run}")
    if not ok:
        log(f"{run}: not started on {os.uname().nodename} {uuid}: the lock is held by {lock}")
        return 4
    try:
        return _drive(run, uuid)
    finally:
        run_lock.release(OUT / "locks", run)


def _evaluate_all(run, env):
    for s in jobs(run):
        log(f"{run}: evalstep {s}")
        r = subprocess.run([trs.PY, str(SCRIPT), "evalstep", run, str(s)], cwd=m.REPO, env=env)
        if r.returncode:
            failed_path(run, s).parent.mkdir(parents=True, exist_ok=True)
            failed_path(run, s).write_text(time.strftime("%m-%d %H:%M:%S") + "\n")


def _drive(run, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4"}
    log(f"{run} on {uuid} ({os.uname().nodename})")
    if run in EVAL_ONLY:
        _evaluate_all(run, env)
        gpu_file(run).unlink(missing_ok=True)
        (OUT / f"finished_{run}.txt").write_text(time.strftime("%F %T") + "\n")
        log(f"{run}: all done")
        return 0
    prepare(run, env)
    local_dir(run).mkdir(parents=True, exist_ok=True)
    if not ckpt_steps(local_dir(run)):
        home = [s for s in ckpt_steps(run_dir(run)) if (run_dir(run) / f"opt{s:09d}.pt").exists()]
        if home:  # never happens unless copied by hand; the local dir is the resume source
            log(f"{run}: resume pair {home[-1]} in {run_dir(run)} ignored (opt files are not kept on /home)")
    train = subprocess.Popen([trs.PY, "-m", "ncond.train_n", *data_flags(run)], cwd=trs.SS, env=env)
    log(f"{run}: train_n pid {train.pid}, saving to {local_dir(run)}")
    evaluating = current = None
    while True:
        code = train.poll()
        for s in sync_home(run):
            log(f"{run}: model {s} copied to {run_dir(run)}")
        if evaluating is not None and evaluating.poll() is not None:
            if evaluating.returncode:
                log(f"{run}: evalstep {current} exited {evaluating.returncode}")
                failed_path(run, current).parent.mkdir(parents=True, exist_ok=True)
                failed_path(run, current).write_text(time.strftime("%m-%d %H:%M:%S") + "\n")
            evaluating = None
        if evaluating is None and jobs(run):
            current = jobs(run)[0]
            log(f"{run}: evalstep {current}")
            evaluating = subprocess.Popen([trs.PY, str(SCRIPT), "evalstep", run, str(current)], cwd=m.REPO, env=env)
        if code is not None and evaluating is None and not jobs(run):
            if (local_dir(run) / "loss.csv").exists():
                copy_atomic(local_dir(run) / "loss.csv", run_dir(run) / "loss.csv")
            pending = [s for s in steps_of(run) if (local_dir(run) / f"model{s:09d}.pt").exists()
                       and not model_path(run, s).exists()]
            if pending:
                time.sleep(30)
                continue
            if code == 0:
                log(f"{run}: all done")
                gpu_file(run).unlink(missing_ok=True)
                (OUT / f"finished_{run}.txt").write_text(time.strftime("%F %T") + "\n")
                return 0
            if code == 3:
                log(f"{run}: train_n yielded (another user on the GPU); moving")
                while True:
                    free = m.free_gpus(exclude=running_gpus() | {uuid})
                    if free:
                        host = free[0][0]
                        if host != os.uname().nodename:
                            subprocess.run(["ssh", "-n", host, f"mkdir -p {local_dir(run)} {LOCAL}/eval"],
                                           check=True, timeout=60)
                            subprocess.run(["rsync", "-a", f"{local_dir(run)}/", f"{host}:{local_dir(run)}/"],
                                           check=True, timeout=3600)
                            log(f"{run}: local save dir copied to {host}")
                        run_lock.release(OUT / "locks", run)
                        start_driver(run, *free[0])
                        return 0
                    log(f"{run}: no free passed A6000; retry in 5 min")
                    time.sleep(300)
            log(f"{run}: train_n exited {code}")
            return code
        time.sleep(30)


# ---------------------------------------------------------------- evaluation (GPU, then CPU)

def gen_dir(run, step, name):
    return LOCAL / "eval" / run / f"s{step}" / name


def gen(run, step):
    import torch

    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, Sampler, write_sketch
    from utils.fixseed import fixseed
    from swiftsketch_final_eval import redraw

    dev = dist_util.dev()
    sampler = Sampler(str(model_path(run, step)), "", GUIDANCE)
    for name in (train_set(run), "opt120"):
        rows = eval_rows(name)
        root = trs.data_root(ref_set(name))
        d = gen_dir(run, step, name)
        feats_all = None
        for n in NS:
            targets = [d / c / Path(f).stem / f"n{n}.svg" for c, f in rows]
            if all(t.with_name(f"n{n}_w5.png").exists() for t in targets):
                continue
            if feats_all is None:
                feats_all = [sketch_utils.load_entry(str(root / c / f))[FEATURES_KEY] for c, f in rows]
            fixseed(n)
            for k in range(0, len(rows), BATCH):
                feats = torch.stack(feats_all[k:k + BATCH]).to(dev)
                scale = torch.full((feats.shape[0],), GUIDANCE, device=dev)
                with torch.no_grad():
                    pts = sampler.diffusion.p_sample_loop(sampler.model, (feats.shape[0], n, 4, 2), noise=None,
                                                          clip_denoised=False, image_features=feats, scale=scale,
                                                          progress=False, device=dev).cpu()
                for p, t in zip(pts, targets[k:k + BATCH]):
                    write_sketch(p, sampler.args, t)
            redraw(d, rows, f"n{n}")
        print(f"{run} s{step} {name}: {len(rows)} x {len(NS)}", flush=True)


def measure_job(job):
    """per image and n: R_elem 4 / 12, eyes, nose at 4 px, eyes / nose strokes, of a w5 PNG and its SVG"""
    from scipy.ndimage import distance_transform_edt

    import teacher_stroke_spread as tss
    from measure_edge_prf import INK_THRESHOLD, load_ink

    name, c, stem, n, png, svg = job
    rs = ref_set(name)
    _, contours = ts.reference(rs)(c, stem)
    dist = distance_transform_edt(~load_ink(Path(png), INK_THRESHOLD, True))
    rec = ts.recalls_at(contours, dist, TOLS)
    row = {"set": name, "class": c, "sample": stem, "n": n}
    for t in TOLS:
        sm = ts.summarize(rec[t])
        row[f"R_elem_{t}"] = sm["R_elem"]
        if t == 4:
            row.update({el: sm[el] for el in FOCUS})
    masks = _masks(rs)(c, stem)
    strokes, erows = tss.measure(masks, ts.svg_512(Path(svg).read_text()), n)
    for el in FOCUS:
        names = [k for k in erows if ts.ALIASES.get(k, k) == el]
        row[f"k_{el}"] = sum(erows[k]["k"] for k in names) if names else ""
    return row


_MASKS = {}


def _masks(rs):
    if rs not in _MASKS:
        _MASKS[rs] = ts.SetMasks(rs)
    return _MASKS[rs]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def score(run, step, workers=4):
    jobs_ = []
    for name in (train_set(run), "opt120"):
        d = gen_dir(run, step, name)
        for c, f in eval_rows(name):
            s = Path(f).stem
            for n in NS:
                jobs_.append((name, c, s, n, str(d / c / s / f"n{n}_w5.png"), str(d / c / s / f"n{n}.svg")))
    with Pool(workers) as pool:
        rows = list(pool.imap(measure_job, jobs_, chunksize=4))
    write_rows(score_path(run, step), [{"run": run, "step": step, **r} for r in rows])


def evalstep(run, step):
    gen(run, step)
    os.chdir(m.REPO)
    score(run, step)
    done_path(run, step).parent.mkdir(parents=True, exist_ok=True)
    done_path(run, step).write_text(json.dumps({"host": os.uname().nodename, "time": time.strftime("%F %T")}))
    return 0


def teacher(workers=8):
    """the teacher V2's w5 PNG and SVG of train_refine_stages on train120 and opt120 -> OUT/scores/teacher.csv"""
    jobs_ = []
    for name in ("train120", "opt120"):
        for c, f in eval_rows(name):
            s = Path(f).stem
            d = trs.gen_dir(ref_set(name), "teacher_V2") / c / s
            for n in NS:
                jobs_.append((name, c, s, n, str(d / f"n{n}_s0_w5.png"), str(d / f"n{n}_s0.svg")))
    with Pool(workers) as pool:
        rows = list(pool.imap(measure_job, jobs_, chunksize=4))
    write_rows(OUT / "scores/teacher.csv", rows)
    return 0


# ---------------------------------------------------------------- report

METRICS = ("R_elem_4", "R_elem_12", "eyes", "nose")
TEACHER_SET = {"mem50": "train120"}  # mem50 is part of train120, whose teacher rows teacher.csv has


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def summarize_rows(student, teacher, samples):
    """{metric: value} of student rows against teacher rows {(set, sample, n): row} on the given samples"""
    out = {}
    pairs = [(s, teacher[(TEACHER_SET.get(s["set"], s["set"]), s["sample"], int(s["n"]))])
             for s in student if s["sample"] in samples]
    for mtr in METRICS:
        ok = [(fnum(s[mtr]), fnum(t[mtr])) for s, t in pairs if not np.isnan(fnum(s[mtr])) and not np.isnan(fnum(t[mtr]))]
        out[mtr] = float(np.mean([a for a, _ in ok]) / np.mean([b for _, b in ok])) if ok else float("nan")
    for el in FOCUS:
        ok = [(fnum(s[f"k_{el}"]), fnum(t[f"k_{el}"])) for s, t in pairs if t[f"k_{el}"] != ""]
        out[f"k_{el}"] = float(np.mean([a for a, _ in ok]) / np.mean([b for _, b in ok])) if ok else float("nan")
        if el == "eyes":
            out["eye1_student"] = float(np.mean([a >= 1 for a, _ in ok])) if ok else float("nan")
            out["eye1_teacher"] = float(np.mean([b >= 1 for _, b in ok])) if ok else float("nan")
    return out


def loss_at(run, step, window=500):
    path = (MEM / "runs/iii500/loss.csv") if run == "n50" else run_dir(run) / "loss.csv"
    if step == 0 or not path.exists():
        return float("nan")
    rows = [r for r in csv.DictReader(path.open(newline="")) if step - window < int(r["step"]) <= step]
    return float(np.mean([float(r["loss"]) for r in rows])) if rows else float("nan")


def fmt_loss(x):
    return "" if np.isnan(x) else f"{x:.3f}"


def report():
    teacher = {(r["set"], r["sample"], int(r["n"])): r for r in csv.DictReader((OUT / "scores/teacher.csv").open())}
    mem50 = {Path(f).stem for _, f in eval_rows("mem50")}
    entries = []
    for path in sorted((OUT / "scores").glob("*_s*.csv")):
        rows = list(csv.DictReader(path.open(newline="")))
        run, step = rows[0]["run"], int(rows[0]["step"])
        for name in {r["set"] for r in rows}:
            rr = [r for r in rows if r["set"] == name]
            samples = {r["sample"] for r in rr}
            views = [(("opt120" if name == "opt120" else "train"), samples)]
            if name != "opt120":
                views.append(("mem50", samples & mem50))
            for view, ss in views:
                for n in (*NS, "all"):
                    sel = rr if n == "all" else [r for r in rr if int(r["n"]) == n]
                    entries.append({"run": run, "step": step, "view": view, "n": n, "images": len(ss),
                                    "loss": loss_at(run, step), **summarize_rows(sel, teacher, ss)})
    order = {"base": 0, "n50": 1, "B200": 2, "A200": 3, "B800": 4, "A800": 5, "B3000": 6, "A3000": 7}
    entries.sort(key=lambda e: (order.get(e["run"], 9), e["step"], str(e["n"])))
    write_rows(OUT / "table.csv", entries)
    names = {"base": "(iii) 500（0）", "n50": "50 枚"}
    md = ["# 学習画像の枚数と目・鼻（50 枚の試験を枚数を変えて）", "",
          "tools/data_scale.py。(iii) 500 から 2e-5 で微調整、拡散モデルの出力（guidance 2.5、精製なし、乱数 0）。"
          "保持率 = 生徒の平均 ÷ 教師 V2 の平均（同じ画像・n）。本数比 = 目（鼻）に割り当てた線の平均 ÷ 教師の平均。"
          "目 ≥ 1 = 目の線が 1 本以上ある画像の割合（生徒・教師）。n = 16・24・32 をまとめた値（n ごとは table.csv）。"
          "損失は loss.csv の保存点までの 500 ステップの平均。B = 10K ステップ、A = 1 枚あたりの学習回数を 50 枚の 10K と同じに。", ""]
    titles = {"train": "学習に使った画像（50 枚は mem50、ほかは train120）", "mem50": "mem50（すべての run に共通の 50 枚）",
              "opt120": "opt120（取り分け）"}
    for view in ("train", "mem50", "opt120"):
        md += [f"## {titles[view]}", "",
               "| run | step | R_elem 4 | R_elem 12 | eyes | nose | 目の本数比 | 鼻の本数比 | 目 ≥ 1 | 損失 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for e in entries:
            if e["view"] != view or e["n"] != "all":
                continue
            md.append(f"| {names.get(e['run'], e['run'])} | {e['step'] // 1000}K | {e['R_elem_4']:.2f} | "
                      f"{e['R_elem_12']:.2f} | {e['eyes']:.2f} | {e['nose']:.2f} | {e['k_eyes']:.2f} | "
                      f"{e['k_nose']:.2f} | {e['eye1_student']:.2f}・{e['eye1_teacher']:.2f} | "
                      f"{fmt_loss(e['loss'])} |")
        md.append("")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print(OUT / "report.md")
    return 0


def publish(hosts):
    """the generated sketches of every host's LOCAL/eval into OUT/gen (rsync, no links)"""
    for host in hosts:
        dst = OUT / "gen"
        dst.mkdir(parents=True, exist_ok=True)
        src = f"{LOCAL}/eval/" if host == os.uname().nodename else f"{host}:{LOCAL}/eval/"
        subprocess.run(["rsync", "-a", "--no-links", src, f"{dst}/"], check=True)
    return 0


# ---------------------------------------------------------------- check

def check():
    """the lists, the 3000 cache's meta against what data_n would build, the planned steps"""
    lines = []
    for size in SIZES:
        rows = rows_of(list_path(size))
        lines.append(f"{size}: {len(rows)} {dict((c, sum(r[0] == c for r in rows)) for c in CLASSES)}")
    for a, b in zip(SIZES, SIZES[1:]):
        assert set(rows_of(list_path(a))) <= set(rows_of(list_path(b))), (a, b)
    assert set(eval_rows("train120")) <= set(rows_of(list_path(200)))
    args = json.loads((m.R3 / "cond_iii/diffusion/args.json").read_text())
    assert Path(args["list"]).read_text() == list_path(3000).read_text() and Path(args["data_root"]) == ROOT
    assert args["sort_by"] == "contour_and_attn" and args["keys"] == ["svg_16s", "svg_24s", "svg_32s"]
    for run, (size, total) in RUNS.items():
        lines.append(f"{run}: {size} images, {total} steps, eval {steps_of(run)}; "
                     f"passes per sample {total * 32 / (size * 3):.0f} (50 x 10K: {10000 * 32 / 150:.0f})")
    print("\n".join(lines))
    return 0


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "drive":
        return drive(args[0], args[args.index("--gpu") + 1])
    if cmd == "evalstep":
        return evalstep(args[0], int(args[1]))
    if cmd == "queue":
        return queue(args)
    if cmd == "launch":
        for run in args:
            free = m.free_gpus(exclude=running_gpus())
            if not free:
                raise SystemExit("no free passed A6000")
            start_driver(run, *free[0])
        return 0
    if cmd == "publish":
        return publish(args)
    return {"select": select, "check": check, "teacher": teacher, "report": report}[cmd]()


if __name__ == "__main__":
    sys.exit(main())
