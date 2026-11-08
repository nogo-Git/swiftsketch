"""Final evaluation of the fine-tuned SwiftSketch conditions (jobs of a worker; GPU).

Images
    heldout    the evaluation hold-out, 600 (outputs/swiftsketch_data/lists/heldout_600.txt,
               features in outputs/swiftsketch_data/heldout)
    unseen40   the 8 classes of the main table that are not ours (SDXL_samples without
               elephant / fish), 40; features computed into outputs/swiftsketch_eval/
               data_unseen40, TEED copied from the main table (~/sketch/eval/teed_images)

Models: cond_i / cond_ii / cond_iii / cond_ref (final.json) and the public weights (the
first n of 32 strokes); n = 16 / 24 / 32, seeds 0 / 1 / 2, guidance 2.5, batch 24
(ncond/generate_n.py). Every sketch is scored twice (tools/swiftsketch_eval.py score):
    n<n>_s<seed>      as generated (224 canvas, stroke-width 2.0, rendered at 512)
    n<n>_s<seed>_w5   drawn again with the main table's line: stroke-width 5.0 at 512
                      (2.1875 on the 224 canvas, rendered at 512)
The optimization (the 120 images of outputs/opt_compare/selection.txt, seed 0): V2
(outputs/opt_compare/runs/T<n>_s0/.../final_svg.svg) and ControlSketch (svg_<n>s of
the original npz), both 512 / 5.0, rendered the same way (tag n<n>_s0_w5).

Jobs (OUT/marks/<job>.done; a worker claims one with mkdir OUT/claims/<job>):
    prep                      lists, unseen40 features, references and TEED
    gen.<model>.<set>.<seed>  generate, draw again, score both
    opt.<V2|CS>               render and score
    latency                   (an RTX 6000 Ada with no other process only) batch 1,
                              24 hold-out images (4 per class), seed 0, every model and n
Before every step the GPU is checked; another user's process: exit 3 (the job is
released and continues from its files on the next worker). A job that fails is written
to OUT/failed/<job> and not claimed again.

--trial: OUT = outputs/swiftsketch_eval/final_trial, 6 hold-out images (the first of
each class in the 120) and 2 of unseen40 (horse_3, teapot_0), seed 0, latency on 2.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_final_eval.py worker [--trial]
       python tools/swiftsketch_final_eval.py jobs [--trial]
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402

PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
SS = REPO / "SwiftSketch"
DATA = REPO / "outputs/swiftsketch_data"
RUNS = REPO / "outputs/swiftsketch_runs"
EV = REPO / "outputs/swiftsketch_eval"
OPT = REPO / "outputs/opt_compare"
SDXL = REPO / "SDXL_samples"
MAIN_TEED = Path.home() / "sketch/eval/teed_images"
UNSEEN_DATA = EV / "data_unseen40"
REFS = {"heldout": EV / "refs/heldout", "unseen40": EV / "refs/unseen40"}
ROOTS = {"heldout": DATA / "heldout", "unseen40": UNSEEN_DATA}
PUBLIC = {"diffusion": str(SS / "save/sketch-diffusion/model000450000.pt"),
          "refine": str(SS / "save/refinement-network/model000430000.pt"), "cut_from": 32}
MODELS = ("cond_iii", "cond_ii", "cond_i", "cond_ref", "public")
SETS = ("heldout", "unseen40")
NS = (16, 24, 32)
SEED = 20261105
W5 = 5.0 * 224 / 512
YIELD = 3


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def rows_of(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


class Ctx:
    def __init__(self, trial):
        self.trial = trial
        self.out = EV / ("final_trial" if trial else "final")
        self.seeds = (0,) if trial else (0, 1, 2)
        self.lists = self.out / "lists"

    def list(self, name):
        return self.lists / f"{name}.txt"

    def jobs(self):
        jobs = ["prep"]
        jobs += [f"gen.{m}.heldout.{s}" for s in self.seeds for m in MODELS]
        jobs += [f"gen.{m}.unseen40.{s}" for s in self.seeds for m in MODELS]
        return jobs + ["opt.V2", "opt.CS", "latency"]


def model_spec(name):
    return PUBLIC if name == "public" else json.loads((RUNS / name / "final.json").read_text())


def check_gpu():
    others = other_users_on(os.environ["CUDA_VISIBLE_DEVICES"])
    if others:
        log(f"YIELD other users on the GPU: {','.join(others)}")
        sys.exit(YIELD)


def run(cmd, cwd=REPO):
    check_gpu()
    log("RUN " + " ".join(map(str, cmd)))
    rc = subprocess.run(list(map(str, cmd)), cwd=cwd).returncode
    if rc == YIELD:
        log("YIELD")
        sys.exit(YIELD)
    if rc:
        raise SystemExit(f"failed ({rc}): {cmd}")


def write_list(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(f"{c} {f}\n" for c, f in rows))
    tmp.replace(path)


def make_lists(ctx):
    heldout = rows_of(DATA / "lists/heldout_600.txt")
    unseen = [(c, p.name) for c in sorted(os.listdir(SDXL)) if c not in ("elephant", "fish")
              for p in sorted((SDXL / c).glob("*.npz"))]
    opt120 = rows_of(OPT / "selection.txt")
    lat = [(c, f) for c in dict.fromkeys(c for c, _ in heldout)
           for f in sorted(random.Random(f"{SEED}-lat-{c}").sample(sorted(f for k, f in heldout if k == c), 4))]
    if ctx.trial:
        first = {}
        for c, f in opt120:
            first.setdefault(c, f)
        heldout = list(first.items())
        unseen = [("horse", "horse_3.npz"), ("teapot", "teapot_0.npz")]
        opt120 = heldout
        lat = heldout[:2]
    for name, rows in (("heldout", heldout), ("unseen40", unseen), ("opt120", opt120), ("latency", lat)):
        write_list(ctx.list(name), rows)


def prep(ctx):
    make_lists(ctx)
    run([PY, "tools/swiftsketch_features_add.py", ctx.list("unseen40"), SDXL, UNSEEN_DATA])
    for c, f in rows_of(ctx.list("unseen40")):
        stem = Path(f).stem
        dest = REFS["unseen40"] / "teed" / c / f"{stem}_teed.png"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(MAIN_TEED / c / f"{stem}_teed.png", dest)
    for s in SETS:
        run([PY, "tools/swiftsketch_eval.py", "refs", ctx.list(s), ROOTS[s], REFS[s]])


def redraw(gen_dir, rows, tag):
    """tag.svg (224 canvas, 2.0) -> tag_w5.png: stroke-width 5.0 at 512."""
    import cairosvg

    for c, f in rows:
        svg = gen_dir / c / Path(f).stem / f"{tag}.svg"
        png = svg.with_name(f"{tag}_w5.png")
        if png.exists():
            continue
        text = svg.read_text()
        if 'width="224"' not in text or not re.search(r'stroke-width="2\.0"', text):
            raise SystemExit(f"{svg}: not a 224 canvas with stroke-width 2.0")
        text = re.sub(r'stroke-width="2\.0"', f'stroke-width="{W5}"', text)
        tmp = png.with_suffix(".tmp")
        tmp.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                         background_color="white"))
        tmp.replace(png)


def gpu_name():
    rows = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True).stdout.splitlines()
    return next(r.split(",", 1)[1].strip() for r in rows if r.startswith(os.environ["CUDA_VISIBLE_DEVICES"]))


def gen(ctx, model, image_set, seed):
    spec = model_spec(model)
    out = ctx.out / "gen" / model / image_set / f"s{seed}"
    rows = rows_of(ctx.list(image_set))
    out.mkdir(parents=True, exist_ok=True)
    before = len(json.loads((out / "generation.json").read_text())["batches"]) if (out / "generation.json").exists() else 0
    run([PY, "-m", "ncond.generate_n", "--model", spec["diffusion"], "--refine", spec["refine"],
         "--cut_from", spec["cut_from"], "--list", ctx.list(image_set), "--data_root", ROOTS[image_set],
         "--n", *NS, "--seeds", seed, "--batch", 24, "--out", out], SS)
    record = json.loads((out / "generation.json").read_text())
    if len(record["batches"]) > before:
        gpus = record.setdefault("gpus", [])
        gpus.append({"batches_from": before, "host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                     "model": gpu_name()})
        (out / "generation.json").write_text(json.dumps(record, indent=1))
    tags = [f"n{n}_s{seed}" for n in NS]
    for tag in tags:
        redraw(out, rows, tag)
    run([PY, "tools/swiftsketch_eval.py", "score", out, ctx.list(image_set), REFS[image_set],
         "--tags", *tags, *[t + "_w5" for t in tags]])


def opt(ctx, method):
    import cairosvg
    import numpy as np

    out = ctx.out / "opt" / method
    rows = rows_of(ctx.list("opt120"))
    for c, f in rows:
        stem = Path(f).stem
        for n in NS:
            png = out / c / stem / f"n{n}_s0_w5.png"
            if png.exists():
                continue
            if method == "V2":
                text = (OPT / f"runs/T{n}_s0/{c}/{stem}/{stem}_{n}_strokes_T{n}_s0/final_svg.svg").read_text()
            else:
                with np.load(OPT / "inputs" / c / f, allow_pickle=True) as d:
                    text = str(d[f"svg_{n}s"])
            if 'width="512"' not in text or not re.search(r'stroke-width="5\.0"', text):
                raise SystemExit(f"{method} {c}/{stem} n={n}: not a 512 canvas with stroke-width 5.0")
            png.parent.mkdir(parents=True, exist_ok=True)
            (png.parent / f"n{n}_s0.svg").write_text(text)
            tmp = png.with_suffix(".tmp")
            tmp.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                             background_color="white"))
            tmp.replace(png)
    run([PY, "tools/swiftsketch_eval.py", "score", out, ctx.list("opt120"), REFS["heldout"],
         "--tags", *[f"n{n}_s0_w5" for n in NS]])


def gpu_pids():
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    return [r for r in rows if r.split(",")[0].strip() == os.environ["CUDA_VISIBLE_DEVICES"]]


def latency(ctx):
    """batch 1 on an empty Ada; a model whose run saw another process is done again"""
    for model in MODELS:
        out = ctx.out / "latency" / model
        if (out / "ok").exists():
            continue
        if gpu_pids():
            log(f"YIELD the GPU is not empty before the latency of {model}")
            sys.exit(YIELD)
        shutil.rmtree(out, ignore_errors=True)
        spec = model_spec(model)
        proc = subprocess.Popen([PY, "-m", "ncond.generate_n", "--model", spec["diffusion"], "--refine",
                                 spec["refine"], "--cut_from", str(spec["cut_from"]), "--list", str(ctx.list("latency")),
                                 "--data_root", str(ROOTS["heldout"]), "--n", *map(str, NS), "--seeds", "0",
                                 "--batch", "1", "--out", str(out)], cwd=SS)
        shared = False
        while proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                shared = shared or len(gpu_pids()) > 1
        if proc.returncode:
            raise SystemExit(f"failed ({proc.returncode}): latency {model}")
        if shared:
            log(f"YIELD another process on the GPU during the latency of {model}; not kept")
            shutil.rmtree(out, ignore_errors=True)
            sys.exit(YIELD)
        (out / "ok").write_text(json.dumps({"host": os.uname().nodename, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                                            "model": gpu_name()}))
        log(f"latency {model} done")


def do(ctx, job):
    kind, *rest = job.split(".")
    if kind == "prep":
        prep(ctx)
    elif kind == "gen":
        gen(ctx, rest[0], rest[1], int(rest[2]))
    elif kind == "opt":
        opt(ctx, rest[0])
    elif kind == "latency":
        latency(ctx)


def worker(ctx):
    marks, claims = ctx.out / "marks", ctx.out / "claims"
    marks.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)
    ada = "Ada" in gpu_name()
    me = ctx.out / "workers" / f"{os.environ['CUDA_VISIBLE_DEVICES']}.json"
    me.parent.mkdir(exist_ok=True)
    me.write_text(json.dumps({"host": os.uname().nodename, "pid": os.getpid(), "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                              "start": time.strftime("%Y-%m-%d %H:%M:%S")}))
    try:
        return work(ctx, marks, claims, ada)
    finally:
        me.unlink(missing_ok=True)


def work(ctx, marks, claims, ada):
    while True:
        if (ctx.out / "STOP").exists():
            log("STOP file")
            return 0
        todo = [j for j in ctx.jobs() if not (marks / f"{j}.done").exists()]
        if not todo:
            log("ALL DONE")
            return 0
        failed = ctx.out / "failed"
        ready = [j for j in todo if (j == "prep" or (marks / "prep.done").exists()) and (j != "latency" or ada)
                 and not (failed / j).exists()]
        job = None
        for j in ready:
            try:
                (claims / j).mkdir()
            except FileExistsError:
                continue
            (claims / j / "who.json").write_text(json.dumps({"host": os.uname().nodename, "pid": os.getpid(),
                                                             "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}))
            job = j
            break
        if job is None:
            log("nothing to claim (the rest is claimed, or needs prep / an Ada)")
            return 0
        log(f"JOB {job}")
        try:
            do(ctx, job)
            (marks / f"{job}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            log(f"DONE {job}")
        except SystemExit as e:
            if e.code != YIELD:  # a failure: not claimed again (OUT/failed/<job>)
                failed.mkdir(exist_ok=True)
                (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e.code}\n")
                log(f"FAILED {job}: {e.code}")
            raise
        except Exception as e:
            failed.mkdir(exist_ok=True)
            (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e!r}\n")
            log(f"FAILED {job}: {e!r}")
            raise
        finally:
            shutil.rmtree(claims / job, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["worker", "jobs"])
    parser.add_argument("--trial", action="store_true")
    opts = parser.parse_args()
    ctx = Ctx(opts.trial)
    if opts.cmd == "jobs":
        print("\n".join(ctx.jobs()))
        return 0
    return worker(ctx)


if __name__ == "__main__":
    sys.exit(main())
