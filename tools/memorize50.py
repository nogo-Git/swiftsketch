"""Can the diffusion learn 50 training images by heart? (iii) 500 and (ii) 500 trained further on 50 of their own
training images only (the user's request of 12/14; GPU, two passed A6000 in parallel, one per condition).

Images     50 of the 120 training images of tools/train_refine_stages.py (OUT_TRS/lists/train120.txt): 8 per
           class, 9 in two classes drawn at random; in each class half from the first 1,200 and half from the
           added 1,800 (the odd one drawn at random); random.Random(SELECT_SEED) -> OUT/lists/mem50.txt,
           OUT/selection.json. The same names for both teachers (cs_3000_same_as_v2 names the same files).
Training   ncond.train_n as the original fine-tuning (outputs/swiftsketch_runs_3000/cond_*/diffusion/args.json):
           svg_16s / 24s / 32s, n 16 24 32 (150 samples), batch 32 (micro 16), lr 2e-5, sort_by
           contour_and_attn; from the condition's diffusion milestones/model000010000.pt with a new optimizer;
           10,000 steps, saved every 1,000 and all kept -> OUT/runs/<cond>/
At the steps 0 (the condition's own weights), 1K, 2K, 3K, 5K, 10K (evalstep, on the training GPU):
  gen      50 images x n 16 24 32, seed 0, guidance 2.5, 50 steps, no refinement, as train_refine_stages.gen
           (generator seeded seed * 1000 + n, list order, batches of 24); at 0 and 10K also guidance 1.0
           -> OUT/gen/<cond>/s<step>_g<g>/<class>/<stem>/n<n>_s0{.svg,_w5.png}
  onestep  the teacher strokes of the training cache (OUT/runs/<cond>/data.pt, normalized as in training) noised
           to t = 1, 5, 11 of the 50 steps (noise std 0.033, 0.089, 0.174: those of t = 10, 50, 100 of the
           1,000-step cosine schedule), one prediction of the plain conditional model (no guidance, no
           refinement): S^0 = pred_xstart of p_mean_variance -> OUT/onestep/<cond>/s<step>.pt and its sketches
           OUT/gen/<cond>/s<step>_one_t<t>/... (the same noise at every step: torch.Generator seeded by
           (image, n, t))
score (CPU) -> OUT/per_image.csv, per_element.csv, per_stroke.csv, OUT/report.md
  R_out / R_elem as train_refine_stages (the run's meta.json elements); retention = mean of the student over
  the mean of its teacher (the teacher's w5 sketches of train_refine_stages) on the same 50 images; the
  agreement with the teacher's ink (P / R / F within 4 px of the teacher's w5 ink); for onestep also the mean
  control point distance (px at 512) of each stroke of S^0 to the same stroke of the teacher, grouped by the
  element of the teacher's stroke (tools/teacher_stroke_spread.py's assignment).

    select                     the 50 images
    launch COND [COND...]      start a driver per condition on a free passed A6000 (ssh + setsid nohup)
    drive COND --gpu UUID      (on the GPU's host) data cache, step 0, training, the evaluations as the
                               checkpoints appear; when train_n yields (another user on the GPU, exit 3), it
                               waits for its evaluation, then starts itself again on another free passed A6000
    evalstep COND STEP         (GPU) gen and onestep of one step
    score                      (CPU)
"""

import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

REPO = trs.REPO
SS = trs.SS
OUT = Path(os.environ.get("MEM_OUT", trs.EV / "memorize50"))
R3 = REPO / "outputs/swiftsketch_runs_3000"
CONDS = {"iii500": {"dir": R3 / "cond_iii", "root": trs.D / "v2_teacher_3000_final", "teacher": "teacher_V2"},
         "ii500": {"dir": R3 / "cond_ii", "root": trs.D / "cs_teacher", "teacher": "teacher_CS"}}
SELECT_SEED = 20261214
NINE = 2
STEPS = (0, 1000, 2000, 3000, 5000, 10000)
TOTAL = 10000
G1_STEPS = (0, 10000)
T_ONE = (1, 5, 11)
NS = (16, 24, 32)
SEED = 0
BATCH = 24
PASS = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v2.txt"
EXCLUDE_HOSTS = {"npalgpu03"}  # handed to other lab members on 11/15 (vault: 環境/GPUサーバ)
TRAIN_FLAGS = ["--keys", "svg_16s", "svg_24s", "svg_32s", "--sort_by", "contour_and_attn", "--micro_batch", "16",
               "--batch_size", "32", "--save_interval", "1000", "--keep_last", "0", "--yield_every", "50",
               "--loss_every", "50", "--n_values", "16", "24", "32", "--lr", "2e-5"]


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- selection

def choose(rows, first_of, seed=SELECT_SEED, nine=NINE):
    """[(class, file)]: 8 per class (9 in `nine` classes drawn first), half first group, half added group"""
    rng = random.Random(seed)
    classes = sorted({c for c, _ in rows})
    big = set(rng.sample(classes, nine))
    out = []
    for cls in classes:
        k = 9 if cls in big else 8
        first = sorted(f for c, f in rows if c == cls and first_of[f])
        added = sorted(f for c, f in rows if c == cls and not first_of[f])
        kf = k // 2 + (rng.random() < 0.5 if k % 2 else 0)
        out += [(cls, f) for f in sorted(rng.sample(first, kf) + rng.sample(added, k - kf))]
    return out


def select():
    rows = trs.rows_of(trs.OUT / "lists/train120.txt")
    runs = trs.train_runs()
    first_of = {f: trs.first_group(runs[Path(f).stem]) for _, f in rows}
    picks = choose(rows, first_of)
    path = OUT / "lists/mem50.txt"
    lines = [f"{c} {f}" for c, f in picks]
    if path.exists() and path.read_text().split("\n")[:-1] != lines:
        raise SystemExit(f"{path} is there with another selection")
    cs = {tuple(r) for r in trs.rows_of(trs.D / "lists/cs_3000_same_as_v2.txt")}
    if not all(tuple(p) in cs for p in picks):
        raise SystemExit("an image is not in the ControlSketch teacher's list")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    record = {"seed": SELECT_SEED, "from": str(trs.OUT / "lists/train120.txt"),
              "per_class": {c: sum(1 for x, _ in picks if x == c) for c in sorted({c for c, _ in picks})},
              "first_group": sum(first_of[f] for _, f in picks), "picks": lines}
    (OUT / "selection.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(lines)} images -> {path}; {record['per_class']}; first group {record['first_group']}")
    return 0


def items():
    return trs.rows_of(OUT / "lists/mem50.txt")


# ---------------------------------------------------------------- GPUs

def passed_a6000():
    out = {}
    for line in PASS.read_text().splitlines():
        host, uuid, name = line.split()
        if name == "A6000" and host not in EXCLUDE_HOSTS:
            out[uuid] = host
    return out


def free_gpus(exclude=()):
    """[(host, uuid)] of the passed A6000 with no process and < 1 GB used"""
    found = []
    passed = passed_a6000()
    for host in sorted(set(passed.values())):
        q = ("nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ==; "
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
            uuid, mem = [x.strip() for x in line.split(",")]
            if uuid in passed and uuid not in busy and int(mem) < 1000 and uuid not in exclude:
                found.append((host, uuid))
    return found


def running_gpus():
    """uuids of the drivers of this experiment (OUT/gpu_<cond>.txt)"""
    return {p.read_text().split()[1] for p in OUT.glob("gpu_*.txt")}


def start_driver(cond, host, uuid):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / f"gpu_{cond}.txt").write_text(f"{host} {uuid}\n")
    logf = OUT / "logs" / f"drive_{cond}.log"
    cmd = (f"cd {REPO} && setsid -f nohup {trs.PY} tools/memorize50.py drive {cond} --gpu {uuid} "
           f">> {logf} 2>&1 < /dev/null")
    subprocess.run(["ssh", "-n", host, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)
    log(f"{cond}: driver on {host} {uuid}")


def launch(conds):
    taken = running_gpus()
    for cond in conds:
        free = free_gpus(exclude=taken)
        if not free:
            raise SystemExit("no free passed A6000")
        host, uuid = free[0]
        start_driver(cond, host, uuid)
        taken.add(uuid)
    return 0


# ---------------------------------------------------------------- the driver

def run_dir(cond):
    return OUT / "runs" / cond


def model_path(cond, step):
    if step == 0:
        return CONDS[cond]["dir"] / "milestones/model000010000.pt"
    return run_dir(cond) / f"model{step:09d}.pt"


def done_path(cond, step):
    return OUT / "done" / f"{cond}_s{step}.json"


def drive(cond, uuid):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "4"}
    base = [trs.PY, "-m"]
    data = ["--save_dir", str(run_dir(cond)), "--list", str(OUT / "lists/mem50.txt"),
            "--data_root", str(CONDS[cond]["root"]), *TRAIN_FLAGS]
    init = ["--init_checkpoint", str(model_path(cond, 0)), "--num_steps", str(TOTAL)]
    log(f"{cond} on {uuid} ({os.uname().nodename})")
    if not (run_dir(cond) / "data.pt").exists():
        subprocess.run(base + ["ncond.data_build_n", *data, *init], cwd=SS, env=env, check=True)
    train = subprocess.Popen(base + ["ncond.train_n", *data, *init], cwd=SS, env=env)
    log(f"train_n pid {train.pid}")
    evaluating = None
    while True:
        code = train.poll()
        if evaluating is not None and evaluating.poll() is not None:
            if evaluating.returncode:
                log(f"evalstep exited {evaluating.returncode}")
            evaluating = None
        if evaluating is None:
            for step in STEPS:
                if not done_path(cond, step).exists() and model_path(cond, step).exists() and \
                        not (OUT / "done" / f"{cond}_s{step}.failed").exists():
                    log(f"evalstep {step}")
                    evaluating = subprocess.Popen([trs.PY, str(REPO / "tools/memorize50.py"), "evalstep", cond,
                                                   str(step)], cwd=REPO, env=env)
                    break
        if code is not None and evaluating is None:
            pending = [s for s in STEPS if not done_path(cond, s).exists()]
            if code == 0 and not pending:
                log("all done")
                (OUT / f"gpu_{cond}.txt").unlink(missing_ok=True)
                return 0
            if code == 0:
                failed = [s for s in pending if (OUT / "done" / f"{cond}_s{s}.failed").exists()]
                log(f"training done; evaluations failed {failed}, pending {pending}")
                return 1
            if code == 3:
                log("train_n yielded (another user on the GPU); moving")
                while True:
                    free = free_gpus(exclude=running_gpus() | {uuid})
                    if free:
                        start_driver(cond, *free[0])
                        return 0
                    log("no free passed A6000; retry in 5 min")
                    time.sleep(300)
            log(f"train_n exited {code}")
            return code
        time.sleep(60)


# ---------------------------------------------------------------- evaluation of one step (GPU)

def noise_for(r, n, t, shape):
    import torch

    g = torch.Generator().manual_seed(1_000_003 * (r + 1) + 1_009 * n + t)
    return torch.randn(shape, generator=g)


def evalstep(cond, step):
    import torch

    sys.path.insert(0, str(SS))
    os.chdir(SS)
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, Sampler, write_sketch
    from swiftsketch_final_eval import redraw
    from utils.fixseed import fixseed

    try:
        rows = items()
        path = model_path(cond, step)
        dev = dist_util.dev()
        features = [sketch_utils.load_entry(str(CONDS[cond]["root"] / c / f))[FEATURES_KEY] for c, f in rows]
        t0 = time.time()
        for g in (2.5, 1.0) if step in G1_STEPS else (2.5,):
            sampler = Sampler(str(path), "", g)
            gdir = OUT / "gen" / cond / f"s{step}_g{g}"
            for n in NS:
                fixseed(SEED * 1000 + n)
                for k in range(0, len(rows), BATCH):
                    feats = torch.stack(features[k:k + BATCH]).to(dev)
                    with torch.no_grad():  # as Sampler.__call__ (refine=False), the device given: the plain
                        # model's parameters() (guidance 1.0) is a list, which p_sample_loop cannot take next() of
                        scale = torch.ones(feats.shape[0], device=dev) * g if g != 1 else None
                        pts = sampler.diffusion.p_sample_loop(sampler.model, (feats.shape[0], n, 4, 2), noise=None,
                                                              clip_denoised=False, image_features=feats,
                                                              scale=scale, progress=False, device=dev).cpu()
                    for p, (c, f) in zip(pts, rows[k:k + BATCH]):
                        write_sketch(p, sampler.args, gdir / c / Path(f).stem / f"n{n}_s{SEED}.svg")
                redraw(gdir, rows, f"n{n}_s{SEED}")
        # one step from the noised teacher
        sampler = Sampler(str(path), "", 1.0)
        cache = torch.load(run_dir(cond) / "data.pt")
        assert len(cache["points"]) == 3 * len(rows) and cache["n"][:3] == list(NS)
        record = {"t": list(T_ONE), "pred": {}, "x0": [], "row": [], "n": []}
        for i, x0 in enumerate(cache["points"]):
            record["x0"].append(x0)
            record["row"].append(i // 3)
            record["n"].append(cache["n"][i])
        for t in T_ONE:
            preds = [None] * len(cache["points"])
            for n in NS:
                idx = [i for i, m in enumerate(cache["n"]) if m == n]
                for k in range(0, len(idx), BATCH):
                    part = idx[k:k + BATCH]
                    x0 = torch.stack([cache["points"][i] for i in part]).to(dev)
                    noise = torch.stack([noise_for(i // 3, n, t, x0.shape[1:]) for i in part]).to(dev)
                    tt = torch.full((len(part),), t, dtype=torch.long, device=dev)
                    feats = torch.stack([cache["features"][cache["feature_index"][i]] for i in part]).to(dev)
                    with torch.no_grad():
                        xt = sampler.diffusion.q_sample(x0, tt, noise=noise)
                        out = sampler.diffusion.p_mean_variance(sampler.model, xt, tt, clip_denoised=False,
                                                                image_features=feats, scale=None)
                    for i, p in zip(part, out["pred_xstart"].cpu()):
                        preds[i] = p
            record["pred"][t] = preds
            odir = OUT / "gen" / cond / f"s{step}_one_t{t}"
            for i, p in enumerate(preds):
                c, f = rows[i // 3]
                write_sketch(p, sampler.args, odir / c / Path(f).stem / f"n{cache['n'][i]}_s{SEED}.svg")
            for n in NS:
                redraw(odir, rows, f"n{n}_s{SEED}")
        if step == 0:  # the teacher strokes of the cache itself, to check them against the teacher's SVG
            tdir = OUT / "gen" / cond / "cache_teacher"
            for i, p in enumerate(cache["points"]):
                c, f = rows[i // 3]
                write_sketch(p, sampler.args, tdir / c / Path(f).stem / f"n{cache['n'][i]}_s{SEED}.svg")
            for n in NS:
                redraw(tdir, rows, f"n{n}_s{SEED}")
        (OUT / "onestep" / cond).mkdir(parents=True, exist_ok=True)
        torch.save(record, OUT / "onestep" / cond / f"s{step}.pt")
        done_path(cond, step).parent.mkdir(parents=True, exist_ok=True)
        done_path(cond, step).write_text(json.dumps({"model": str(path), "seconds": time.time() - t0,
                                                     "host": os.uname().nodename,
                                                     "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        print(f"{cond} step {step}: {time.time() - t0:.0f} s", flush=True)
        return 0
    except Exception:
        done_path(cond, step).parent.mkdir(parents=True, exist_ok=True)
        (OUT / "done" / f"{cond}_s{step}.failed").write_text(time.strftime("%m-%d %H:%M:%S") + "\n")
        raise


# ---------------------------------------------------------------- score (CPU)

def stroke_distance(pred, x0, scale):
    """mean distance (px) of the 4 control points of each stroke, (n, 4, 2) normalized -> (n,)"""
    return (np.linalg.norm(np.asarray(pred) - np.asarray(x0), axis=-1) * scale).mean(axis=-1)


def ink_agreement(student_png, teacher_png):
    from scipy.ndimage import distance_transform_edt

    import swiftsketch_final_summary as summary
    from measure_edge_prf import INK_THRESHOLD, load_ink

    s = load_ink(student_png, INK_THRESHOLD, True)
    t = load_ink(teacher_png, INK_THRESHOLD, True)
    if not s.any() or not t.any():
        return 0.0, 0.0, 0.0
    p = float((s & (distance_transform_edt(~t) <= summary.SIGMA)).sum() / s.sum())
    r = float((t & (distance_transform_edt(~s) <= summary.SIGMA)).sum() / t.sum())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def element_recalls(contours, png):
    from scipy.ndimage import distance_transform_edt

    import swiftsketch_final_summary as summary
    from measure_edge_prf import INK_THRESHOLD, load_ink

    ink = load_ink(png, INK_THRESHOLD, True)
    near = distance_transform_edt(~ink) <= summary.SIGMA
    return {name: float((c & near).sum() / c.sum()) for name, c in contours.items()}


def score():
    import torch

    import teacher_stroke_spread as tss

    rows = items()
    built, cache = tss.Masks(), {}

    def masks(c, stem):
        if (c, stem) not in cache:
            cache[(c, stem)] = built(c, stem)
        return cache[(c, stem)]

    image_rows, element_rows, stroke_rows = [], [], []
    done = sorted(p.stem for p in (OUT / "done").glob("*.json"))
    for cond, spec in CONDS.items():
        steps = [s for s in STEPS if f"{cond}_s{s}" in done]
        variants = [("teacher", None, None, trs.gen_dir("train", spec["teacher"]))]
        if steps and steps[0] == 0:
            variants.append(("cache_teacher", 0, None, OUT / "gen" / cond / "cache_teacher"))
        for s in steps:
            for g in (2.5, 1.0) if s in G1_STEPS else (2.5,):
                variants.append((f"gen_g{g}", s, None, OUT / "gen" / cond / f"s{s}_g{g}"))
            for t in T_ONE:
                variants.append(("onestep", s, t, OUT / "gen" / cond / f"s{s}_one_t{t}"))
        for kind, s, t, d in variants:
            for c, f in rows:
                stem = Path(f).stem
                ref = masks(c, stem)
                for n in NS:
                    png = d / c / stem / f"n{n}_s{SEED}_w5.png"
                    teacher_png = trs.gen_dir("train", spec["teacher"]) / c / stem / f"n{n}_s0_w5.png"
                    rec = element_recalls(ref["contours"], png)
                    out_rec = element_recalls({"outline": ref["outline"]}, png)["outline"]
                    p, r, fv = ink_agreement(png, teacher_png)
                    base = {"cond": cond, "kind": kind, "step": s if s is not None else "", "t": t or "",
                            "n": n, "class": c, "sample": stem}
                    image_rows.append({**base, "R_out": out_rec,
                                       "R_elem": float(np.mean(list(rec.values()))) if rec else "",
                                       "P_teacher": p, "R_teacher": r, "F_teacher": fv})
                    for name, v in rec.items():
                        element_rows.append({**base, "element": tss.ALIASES.get(name, name), "recall": v})
        # onestep: per stroke control point distance, by the element of the teacher's stroke
        for s in steps:
            rec = torch.load(OUT / "onestep" / cond / f"s{s}.pt")
            scale_px = 512 / 224 * 224 / 2 / 2.0  # normalized [-2, 2] (scaling 2.0) -> 224 px -> 512 px
            for i, x0 in enumerate(rec["x0"]):
                c, f = rows[rec["row"][i]]
                stem = Path(f).stem
                ref = masks(c, stem)
                pts512 = ((np.asarray(x0) / 2.0 + 1) / 2) * 512  # (n, 4, 2) control points at 512
                labels = []
                for cp in pts512:
                    pts = tss.sample_path(cp[None])
                    lab, _ = tss.assign_stroke(tss.label_points(pts, ref["dilated"], ref["areas"], ref["shape"]),
                                               ref["areas"])
                    labels.append(lab if lab in ref["contours"] or lab == tss.OTHER else "unmeasured")
                for t in rec["t"]:
                    dist = stroke_distance(rec["pred"][t][i], x0, scale_px)
                    ab = alphas_cumprod()[t]  # the noised input itself, before the prediction
                    xt = np.sqrt(ab) * np.asarray(x0) + np.sqrt(1 - ab) * noise_for(rec["row"][i], rec["n"][i], t,
                                                                                    tuple(x0.shape)).numpy()
                    dist_in = stroke_distance(xt, x0, scale_px)
                    for j, (lab, dv, di) in enumerate(zip(labels, dist, dist_in)):
                        stroke_rows.append({"cond": cond, "step": s, "t": t, "n": rec["n"][i], "class": c,
                                            "sample": stem, "stroke": j, "label": tss.ALIASES.get(lab, lab),
                                            "dist_px": float(dv), "dist_noised_px": float(di)})
    for name, rs in (("per_image", image_rows), ("per_element", element_rows), ("per_stroke", stroke_rows)):
        with (OUT / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print(f"{len(rs)} rows -> {OUT / f'{name}.csv'}")
    report(image_rows, element_rows, stroke_rows)
    return 0


def alphas_cumprod(_cache=[]):
    """of the diffusion of the conditions (cosine, cos_power 0.4, 50 steps: their args.json)"""
    if not _cache:
        sys.path.insert(0, str(SS))
        from diffusion.gaussian_diffusion import get_named_beta_schedule

        args = json.loads((CONDS["iii500"]["dir"] / "diffusion/args.json").read_text())
        for cond in CONDS:
            other = json.loads((CONDS[cond]["dir"] / "diffusion/args.json").read_text())
            assert all(other[k] == args[k] for k in ("noise_schedule", "diffusion_steps", "cos_power"))
        betas = get_named_beta_schedule(args["noise_schedule"], args["diffusion_steps"], 1.0, args["cos_power"])
        _cache.append(np.cumprod(1 - np.asarray(betas, dtype=np.float64)))
    return _cache[0]


def mean(xs):
    xs = [float(x) for x in xs if x != ""]
    return float(np.mean(xs)) if xs else float("nan")


def report(image_rows, element_rows, stroke_rows):
    lines = ["# 少数の画像（50 枚）を覚えきれるか", "",
             "tools/memorize50.py。保持率 = 生徒の平均 ÷ 同じ 50 枚の教師の平均（学習した教師）。精製は通さない。", ""]
    teacher = {}
    for cond in CONDS:
        for n in NS:
            rs = [r for r in image_rows if r["cond"] == cond and r["kind"] == "teacher" and r["n"] == n]
            teacher[(cond, n)] = {m: mean(r[m] for r in rs) for m in ("R_out", "R_elem")}
            ers = [r for r in element_rows if r["cond"] == cond and r["kind"] == "teacher" and r["n"] == n]
            for el in ("eyes", "nose"):
                teacher[(cond, n, el)] = mean(r["recall"] for r in ers if r["element"] == el)
    lines += ["## 教師（50 枚）と、学習のキャッシュの線から描き直した教師", "",
              "| 条件 | n | R_out | R_elem | キャッシュの教師 R_elem | キャッシュの教師 F（教師のインクとの一致） |",
              "|---|---|---|---|---|---|"]
    for cond in CONDS:
        for n in NS:
            cs = [r for r in image_rows if r["cond"] == cond and r["kind"] == "cache_teacher" and r["n"] == n]
            lines.append(f"| {cond} | {n} | {teacher[(cond, n)]['R_out']:.3f} | {teacher[(cond, n)]['R_elem']:.3f} | "
                         f"{mean(r['R_elem'] for r in cs):.3f} | {mean(r['F_teacher'] for r in cs):.3f} |")
    lines += ["", "## 生成（guidance 2.5、50 ステップ、乱数 0）：R_elem の保持率（R_out の保持率、教師との F）", ""]
    steps = sorted({r["step"] for r in image_rows if r["kind"] == "gen_g2.5"})
    lines += ["| 条件 | n | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + " |",
              "|---|---|" + "---|" * len(steps)]
    for cond in CONDS:
        for n in NS:
            cells = []
            for s in steps:
                rs = [r for r in image_rows if r["cond"] == cond and r["kind"] == "gen_g2.5" and r["n"] == n
                      and r["step"] == s]
                if not rs:
                    cells.append("")
                    continue
                cells.append(f"{mean(r['R_elem'] for r in rs) / teacher[(cond, n)]['R_elem']:.2f}"
                             f"（{mean(r['R_out'] for r in rs) / teacher[(cond, n)]['R_out']:.2f}、"
                             f"F {mean(r['F_teacher'] for r in rs):.2f}）")
            lines.append(f"| {cond} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "eyes・nose の保持率（生成、guidance 2.5）", "",
              "| 条件 | 要素 | n | " + " | ".join(f"{s // 1000}K" if s else "0" for s in steps) + " |",
              "|---|---|---|" + "---|" * len(steps)]
    for cond in CONDS:
        for el in ("eyes", "nose"):
            for n in NS:
                cells = []
                for s in steps:
                    v = mean(r["recall"] for r in element_rows if r["cond"] == cond and r["kind"] == "gen_g2.5"
                             and r["n"] == n and r["step"] == s and r["element"] == el)
                    cells.append(f"{v / teacher[(cond, n, el)]:.2f}" if teacher[(cond, n, el)] else "")
                lines.append(f"| {cond} | {el} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "## guidance 1.0 と 2.5（R_elem の保持率、1.0 − 2.5）", "",
              "| 条件 | step | n | 2.5 | 1.0 | 差 |", "|---|---|---|---|---|---|"]
    for cond in CONDS:
        for s in G1_STEPS:
            for n in NS:
                v = {}
                for g in (2.5, 1.0):
                    rs = [r for r in image_rows if r["cond"] == cond and r["kind"] == f"gen_g{g}" and r["n"] == n
                          and r["step"] == s]
                    v[g] = mean(r["R_elem"] for r in rs) / teacher[(cond, n)]["R_elem"] if rs else float("nan")
                if np.isnan(v[1.0]):
                    continue
                lines.append(f"| {cond} | {s} | {n} | {v[2.5]:.2f} | {v[1.0]:.2f} | {v[1.0] - v[2.5]:+.2f} |")
    lines += ["", "## 1 ステップで戻す（教師の線にノイズ、1 回の予測、精製なし）", "",
              "R_elem・R_out の保持率と、線ごとの制御点のずれ（px、512 の画面、教師の線の要素ごと、n をまとめる）", ""]
    groups = ("eyes", "nose", "elements_other", "other", "all")
    lines += ["| 条件 | t | step | R_elem 保持率 | R_out 保持率 | eyes 保持率 | nose 保持率 | " +
              " | ".join(f"ずれ {g}" for g in groups) + " | ノイズを入れただけのずれ all |",
              "|---|---|---|---|---|---|---|" + "---|" * (len(groups) + 1)]
    for cond in CONDS:
        for t in T_ONE:
            for s in steps:
                rs = [r for r in image_rows if r["cond"] == cond and r["kind"] == "onestep" and r["t"] == t
                      and r["step"] == s]
                if not rs:
                    continue
                re_ = np.mean([mean(r["R_elem"] for r in rs if r["n"] == n) / teacher[(cond, n)]["R_elem"]
                               for n in NS])
                ro = np.mean([mean(r["R_out"] for r in rs if r["n"] == n) / teacher[(cond, n)]["R_out"] for n in NS])
                el = {}
                for e in ("eyes", "nose"):
                    el[e] = np.mean([mean(r["recall"] for r in element_rows if r["cond"] == cond
                                          and r["kind"] == "onestep" and r["t"] == t and r["step"] == s
                                          and r["n"] == n and r["element"] == e) / teacher[(cond, n, e)] for n in NS])
                ss = [r for r in stroke_rows if r["cond"] == cond and r["t"] == t and r["step"] == s]
                d = {"eyes": mean(r["dist_px"] for r in ss if r["label"] == "eyes"),
                     "nose": mean(r["dist_px"] for r in ss if r["label"] == "nose"),
                     "elements_other": mean(r["dist_px"] for r in ss
                                            if r["label"] not in ("eyes", "nose", "other", "unmeasured")),
                     "other": mean(r["dist_px"] for r in ss if r["label"] == "other"),
                     "all": mean(r["dist_px"] for r in ss)}
                lines.append(f"| {cond} | {t} | {s // 1000}K | {re_:.2f} | {ro:.2f} | {el['eyes']:.2f} | "
                             f"{el['nose']:.2f} | " + " | ".join(f"{d[g]:.1f}" for g in groups) +
                             f" | {mean(r['dist_noised_px'] for r in ss):.1f} |")
    lines += ["", "R_elem・R_out・eyes・nose の保持率は n = 16・24・32 の保持率の平均。other は要素のマスクに入らない線"
              "（主に外形）。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report.md")


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "select":
        return select()
    if cmd == "launch":
        return launch(args)
    if cmd == "drive":
        return drive(args[0], args[args.index("--gpu") + 1])
    if cmd == "evalstep":
        return evalstep(args[0], int(args[1]))
    if cmd == "score":
        return score()
    if cmd == "free":
        print(free_gpus(exclude=running_gpus()))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
