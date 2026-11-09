"""Seconds of V2 and its SAM3 on the RTX 6000 Ada of npalgpu01, with nothing else on the GPU.

The 6 images of the ControlSketch timing (outputs/opt_compare/cs_timing/selection.txt),
copies of the original npz (outputs/opt_compare/inputs, never written) in OUT/inputs.
Per image, in this order:

    sam3      tools/teacher_v2.py's SAM3 step (the settings of the comparison with the
              optimization: tools/opt_compare.py sam3) in a process of its own, into the
              new cache OUT/runs/_semantic_cache
    T16/24/32 object_sketching_table_v2.py --zero_order interior, mode d0b, beta 0.5, seed 0
              (the arguments of run_one of ControlSketch/run_v2_chain.sh at 67e8d749267, as
              tools/run_opt_compare_dist.sh), with the cache of the sam3 step, as in the
              comparison; 2,000 iterations: mtime of svg_to_png/iter_2000.png - iter_0000.png

Wall seconds -> OUT/times.csv. The GPU must hold no compute process at all (of anyone,
mine included) on two looks INTERVAL (300) s apart before a step; during the step it is
looked at every 15 s, and a process not of this step stops it: its time and output are not
kept, and the worker waits again for an empty GPU (it never touches other processes).
OUT/STOP stops the worker after the step.

Usage (detached, on npalgpu01):
    CUDA_VISIBLE_DEVICES=GPU-1962d456-... setsid nohup python tools/v2_timing.py worker >> OUT/worker.log 2>&1 < /dev/null &
    python tools/v2_timing.py report      OUT/summary.md (with the ControlSketch times)
"""

import csv
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from cs_timing import descends, gpu_pids  # noqa: E402

OUT = REPO / "outputs/v2_timing"
CS_TIMING = REPO / "outputs/opt_compare/cs_timing"
CS_DIR = REPO / "ControlSketch"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
SAM3_PY = "/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python"
ELEMENTS = Path.home() / "sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
GPU = "GPU-1962d456-2ae3-bf5e-36e3-af847867aa0b"
NS = (16, 24, 32)
INTERVAL = int(os.environ.get("INTERVAL", 300))
FIELDS = ["class", "sample", "step", "seconds", "loop", "cache_before", "cache_after", "host", "gpu", "model", "start"]


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def chosen():
    return [line.split() for line in (OUT / "selection.txt").read_text().splitlines() if line.strip()]


def done():
    path = OUT / "times.csv"
    return {(r["sample"], r["step"]) for r in csv.DictReader(path.open())} if path.exists() else set()


def cache_entries():
    cache = OUT / "runs/_semantic_cache"
    return set(cache.iterdir()) if cache.exists() else set()


def run_dir(cls, sample, n):
    return OUT / "runs" / f"T{n}_s0" / cls / sample / f"{sample}_{n}_strokes_T{n}_s0"


def command(cls, target, n):
    """run_one (run_v2_chain.sh at 67e8d749267) with root runs, tag T{n}_s0, mode d0b, beta 0.5"""
    sample = target.stem
    return [PY, "object_sketching_table_v2.py", "--zero_order", "interior",
            "--target", str(target), "--output_dir", str(OUT / "runs" / f"T{n}_s0" / cls),
            "--wandb_name", f"{sample}_{n}_strokes_T{n}_s0", "--num_strokes", str(n), "--seed", "0",
            "--object_name", cls, "--save_svg_in_dict", "0", "--annotate_clip_score", "0",
            "--init_placement", "semantic",
            "--semantic_parts", "auto", "--semantic_segmenter", "sam3", "--sam3_python", SAM3_PY,
            "--sam3_confidence_threshold", "0.3", "--semantic_fallback", "error", "--geo_anchor_weight", "0",
            "--geo_hold", "0.2", "--element_candidates", "commonsketch", "--candidate_filter", "all",
            "--use_caption", "false", "--element_source", "all", "--weight_source", "table",
            "--instance_floor", "per_element", "--outline_budget_ratio", "0.5", "--union_area_check", "true",
            "--duplicate_mask_iou", "0.9", "--commonsketch_elements_path", str(ELEMENTS),
            "--cache_dir", str(OUT / "runs/_semantic_cache")]


def empty(gpu):
    row = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    used = next((int(r.split(",")[1]) for r in row.splitlines() if r.startswith(gpu)), None)
    return used is not None and used < 1024 and not gpu_pids(gpu)


def wait_empty(gpu):
    streak = 0
    while True:
        if (OUT / "STOP").exists():
            return False
        streak = streak + 1 if empty(gpu) else 0
        if streak >= 2:
            return True
        time.sleep(INTERVAL)


def step(gpu, model, cls, target, name):
    """True: done and kept; False: stopped by another process"""
    sample = target.stem
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if name == "sam3":
        (OUT / "sam3" / cls / f"{sample}.json").unlink(missing_ok=True)
        cmd, cwd = [PY, str(Path(__file__).resolve()), "sam3", cls, str(target)], REPO
    else:
        n = int(name[1:])
        shutil.rmtree(run_dir(cls, sample, n), ignore_errors=True)
        cmd, cwd = command(cls, target, n), CS_DIR
    before = cache_entries()
    start, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
    with (OUT / "logs" / f"{sample}_{name}.log").open("w") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=f, start_new_session=True)
        while proc.poll() is None:
            try:
                proc.wait(timeout=15)  # not sleep: the seconds would be rounded up to the next look
            except subprocess.TimeoutExpired:
                pass
            foreign = [p for p in gpu_pids(gpu) if not descends(p, proc.pid)]
            if foreign and proc.poll() is None:
                os.killpg(proc.pid, 15)
                proc.wait()
                for entry in cache_entries() - before:
                    shutil.rmtree(entry, ignore_errors=True)
                log(f"YIELD another process on {gpu} during {sample} {name} (pids {foreign}); stopped, not kept")
                return False
    seconds = round(time.time() - t0, 1)
    if proc.returncode:
        raise SystemExit(f"failed ({proc.returncode}): {sample} {name}, see {OUT}/logs/{sample}_{name}.log")
    loop = ""
    if name != "sam3":
        d = run_dir(cls, sample, int(name[1:]))
        if not (d / "final_svg.svg").is_file():
            raise SystemExit(f"no final_svg.svg: {d}")
        loop = round((d / "svg_to_png/iter_2000.png").stat().st_mtime - (d / "svg_to_png/iter_0000.png").stat().st_mtime, 1)
    path = OUT / "times.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"class": cls, "sample": sample, "step": name, "seconds": seconds, "loop": loop,
                    "cache_before": len(before), "cache_after": len(cache_entries()),
                    "host": os.uname().nodename, "gpu": gpu, "model": model, "start": start})
    log(f"{cls}/{sample} {name}: {seconds} s{f' (2,000 iterations {loop} s)' if loop != '' else ''}")
    return True


def worker():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    model = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout
    model = next(line.split(",", 1)[1].strip() for line in model.splitlines() if line.startswith(gpu))
    if gpu != GPU or "Ada" not in model:
        raise SystemExit(f"{gpu} ({model}) is not the Ada of npalgpu01")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    log(f"WORKER pid {os.getpid()} {gpu} {model}")
    steps = [(cls, OUT / "inputs" / cls / name, s) for cls, name in chosen() for s in ("sam3", *(f"T{n}" for n in NS))]
    while True:
        todo = [(c, t, s) for c, t, s in steps if (t.stem, s) not in done()]
        if not todo:
            log("ALL DONE")
            return report()
        if not wait_empty(gpu):
            log("STOP file")
            return 0
        log(f"GPU empty on two looks; {len(todo)} steps left")
        for cls, target, name in todo:
            if (OUT / "STOP").exists() or not empty(gpu) or not step(gpu, model, cls, target, name):
                break


def sam3(cls, target):
    import teacher_v2

    teacher_v2.OUT = OUT
    teacher_v2.sam3(cls, target)
    return 0


def report():
    rows = list(csv.DictReader((OUT / "times.csv").open()))
    lines = ["# V2 と ControlSketch の時間（npalgpu01 の RTX 6000 Ada、GPU にほかのプロセスなし）", "",
             "秒、6 枚の平均（中央値）。V2 は SAM3 を別に測り、最適化は SAM3 のキャッシュを使う（最適化との比較と同じ）。", "",
             "| 手法 | 何を | n | 平均 | 中央値 | 最小–最大 | 数 |", "|---|---|---|---|---|---|---|"]

    def line(method, what, n, values):
        lines.append(f"| {method} | {what} | {n} | {statistics.mean(values):.1f} | {statistics.median(values):.1f} | "
                     f"{min(values):.1f}–{max(values):.1f} | {len(values)} |")

    sam = [float(r["seconds"]) for r in rows if r["step"] == "sam3"]
    if sam:
        line("V2", "SAM3（1 枚ずつ別のプロセス）", "-", sam)
    for n in NS:
        rs = [r for r in rows if r["step"] == f"T{n}"]
        if rs:
            line("V2", "2,000 iterations", n, [float(r["loop"]) for r in rs])
            line("V2", "whole run", n, [float(r["seconds"]) for r in rs])
            if sam:
                line("V2", "SAM3 + whole run", n, [float(r["seconds"]) + float(s["seconds"]) for r in rs
                                                    for s in rows if s["step"] == "sam3" and s["sample"] == r["sample"]])
    for n in NS:
        cs = [r for r in csv.DictReader((CS_TIMING / "times.csv").open()) if int(r["n"]) == n]
        loops, wholes = [], []
        for r in cs:  # as tools/swiftsketch_final_summary.py: the whole run up to its last file
            d = CS_TIMING / "runs" / r["sample"] / f"{r['sample']}_{n}_strokes"
            loops.append((d / "svg_to_png/iter_2000.png").stat().st_mtime - (d / "svg_to_png/iter_0000.png").stat().st_mtime)
            wholes.append(max(p.stat().st_mtime for p in d.iterdir()) - time.mktime(time.strptime(r["start"], "%Y-%m-%d %H:%M:%S")))
        if cs:
            line("ControlSketch", "2,000 iterations", n, loops)
            line("ControlSketch", "whole run", n, wholes)
    hit = [r for r in rows if r["step"] != "sam3" and r["cache_before"] != r["cache_after"]]
    lines += ["", f"最適化のうち SAM3 のキャッシュが増えた（SAM3 を自分で走らせた）回: {len(hit)}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "worker" and len(sys.argv) == 2:
        return worker()
    if cmd == "sam3" and len(sys.argv) == 4:
        return sam3(sys.argv[2], sys.argv[3])
    if cmd == "report" and len(sys.argv) == 2:
        return report()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
