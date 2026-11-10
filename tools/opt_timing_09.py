"""Seconds of ControlSketch and V2 (with its SAM3) on an RTX 6000 Ada of npalgpu09, if the Ada of
npalgpu01 is not free for tools/v2_timing.py by 2026-11-10 09:00.

The 6 images of the ControlSketch timing (outputs/opt_compare/cs_timing/selection.txt; copies
of the original npz of outputs/opt_compare/inputs): per image, in this order,

    sam3, T16, T24, T32   V2 as tools/v2_timing.py (SAM3 in a process of its own into the new
                          cache OUT/runs/_semantic_cache, then object_sketching_table_v2.py
                          with that cache; its command() and paths, under OUT)
    CS16, CS24, CS32      ControlSketch as tools/cs_timing.py (~/sketch/swiftsketch-controlsketch/
                          run_controlsketch_var_data.py, its defaults, on copies in OUT/cs_inputs,
                          which it writes into). npalgpu09 has no ffmpeg, which it calls for
                          its video at the end: OUT/bin/ffmpeg links to the ffmpeg of
                          mysketch_env's imageio_ffmpeg (4.2.2) and is put first on PATH for
                          these runs only

Wall seconds -> OUT/times.csv. A step starts only on a GPU with no compute process at all (of
anyone, mine included) and < 1 GiB used; during it the GPU is looked at every 15 s, and a
process not of the step stops it: its time and output are not kept, the worker exits (3).

    prepare   the copies and OUT/bin/ffmpeg
    sched     (detached, on npalgpu01) waits until 2026-11-10 09:00; if tools/v2_timing.py has
              started a step by then (outputs/v2_timing/logs not empty) it leaves it and exits;
              otherwise it writes outputs/v2_timing/STOP (that worker leaves after its next look
              at the GPU) and, every 300 s, starts a worker on an Ada of npalgpu09 found free on
              two scans in a row (one worker at a time); exits when the 42 steps are done (then
              report) or after 3 workers in a row without a new step. OUT/STOP stops it.
    worker    (on npalgpu09, CUDA_VISIBLE_DEVICES = an Ada) the steps not done
    report    OUT/summary.md: npalgpu01 (tools/cs_timing.py, tools/v2_timing.py if any) and
              npalgpu09 side by side; the 2,000 iterations (mtime of svg_to_png/iter_2000.png -
              iter_0000.png), the whole run (V2: wall seconds; ControlSketch: from its start to
              the last file of its output, as tools/swiftsketch_final_summary.py), SAM3

Usage: python tools/opt_timing_09.py prepare | sched | worker | report
"""

import csv
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import v2_timing  # noqa: E402
from cs_timing import descends, gpu_pids  # noqa: E402

OUT = REPO / "outputs/opt_timing_09"
v2_timing.OUT = OUT  # command(), run_dir(), cache_entries() of v2_timing work under OUT
V2_01 = REPO / "outputs/v2_timing"
CS_01 = REPO / "outputs/opt_compare/cs_timing"
CS_REPO = Path.home() / "sketch/swiftsketch-controlsketch"
PY = v2_timing.PY
FFMPEG = Path(PY).parents[1] / "lib/python3.9/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2"
HOST = "npalgpu09"
ADAS = ("GPU-4a4787ae-3842-0668-44a2-8a4d1b1e038f", "GPU-9badce25-677f-6e96-8c47-5cadd9fb330a")
SWITCH_AT = time.mktime(time.strptime("2026-11-10 09:00", "%Y-%m-%d %H:%M"))
NS = (16, 24, 32)
STEPS = ("sam3", *(f"T{n}" for n in NS), *(f"CS{n}" for n in NS))
FIELDS = ["class", "sample", "step", "seconds", "loop", "whole_files", "cache_before", "cache_after", "host", "gpu",
          "model", "start"]


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def chosen():
    return [line.split() for line in (CS_01 / "selection.txt").read_text().splitlines() if line.strip()]


def done():
    path = OUT / "times.csv"
    return {(r["sample"], r["step"]) for r in csv.DictReader(path.open())} if path.exists() else set()


def prepare():
    for cls, name in chosen():
        for kind in ("inputs", "cs_inputs"):
            dest = OUT / kind / cls / name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / "outputs/opt_compare/inputs" / cls / name, dest)
    (OUT / "selection.txt").write_text((CS_01 / "selection.txt").read_text())
    (OUT / "bin").mkdir(parents=True, exist_ok=True)
    if not (OUT / "bin/ffmpeg").exists():
        (OUT / "bin/ffmpeg").symlink_to(FFMPEG)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(chosen())} images, {OUT / 'bin/ffmpeg'} -> {FFMPEG}")
    return 0


def cs_dir(sample, n):
    return OUT / "cs_runs" / sample / f"{sample}_{n}_strokes"


def empty(gpu):
    return v2_timing.empty(gpu)


def step(gpu, model, cls, name):
    """True: done and kept; False: stopped by another process"""
    target = OUT / "inputs" / cls / f"{name_of(cls)}"
    sample = target.stem
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if name == "sam3":
        (OUT / "sam3" / cls / f"{sample}.json").unlink(missing_ok=True)
        cmd, cwd = [PY, str(Path(__file__).resolve()), "sam3", cls, str(target)], REPO
    elif name.startswith("T"):
        n = int(name[1:])
        shutil.rmtree(v2_timing.run_dir(cls, sample, n), ignore_errors=True)
        cmd, cwd = v2_timing.command(cls, target, n), v2_timing.CS_DIR
    else:
        n = int(name[2:])
        shutil.rmtree(cs_dir(sample, n), ignore_errors=True)
        cmd = [PY, "run_controlsketch_var_data.py", "--input_root", str(OUT / "cs_inputs"), "--output_dir",
               str(OUT / "cs_runs"), "--categories", cls, "--strokes", str(n), "--rerun_existing"]
        cwd = CS_REPO
        env = dict(os.environ, PATH=f"{OUT / 'bin'}:{os.environ['PATH']}")
    before = v2_timing.cache_entries()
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
                for entry in v2_timing.cache_entries() - before:
                    shutil.rmtree(entry, ignore_errors=True)
                log(f"YIELD another process on {gpu} during {sample} {name} (pids {foreign}); stopped, not kept")
                return False
    seconds = round(time.time() - t0, 1)
    if proc.returncode:
        raise SystemExit(f"failed ({proc.returncode}): {sample} {name}, see {OUT}/logs/{sample}_{name}.log")
    loop = whole = ""
    if name != "sam3":
        d = v2_timing.run_dir(cls, sample, int(name[1:])) if name.startswith("T") else cs_dir(sample, int(name[2:]))
        if not (d / "final_svg.svg").is_file():
            raise SystemExit(f"no final_svg.svg: {d}")
        loop = round((d / "svg_to_png/iter_2000.png").stat().st_mtime - (d / "svg_to_png/iter_0000.png").stat().st_mtime, 1)
        whole = round(max(p.stat().st_mtime for p in d.iterdir()) - t0, 1)
    path = OUT / "times.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"class": cls, "sample": sample, "step": name, "seconds": seconds, "loop": loop, "whole_files": whole,
                    "cache_before": len(before), "cache_after": len(v2_timing.cache_entries()),
                    "host": os.uname().nodename, "gpu": gpu, "model": model, "start": start})
    log(f"{cls}/{sample} {name}: {seconds} s{f' (2,000 iterations {loop} s)' if loop != '' else ''}")
    return True


def name_of(cls):
    return next(name for c, name in chosen() if c == cls)


def worker():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    rows = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout
    model = next(line.split(",", 1)[1].strip() for line in rows.splitlines() if line.startswith(gpu))
    if os.uname().nodename != HOST or gpu not in ADAS or "Ada" not in model:
        raise SystemExit(f"{os.uname().nodename} {gpu} ({model}) is not an Ada of {HOST}")
    log(f"WORKER pid {os.getpid()} {gpu} {model}")
    for cls, name in chosen():
        for s in STEPS:
            if (Path(name).stem, s) in done():
                continue
            if (OUT / "STOP").exists():
                log("STOP file")
                return 0
            if not empty(gpu):
                log(f"YIELD the GPU {gpu} is not empty before {cls} {s}")
                return 3
            if not step(gpu, model, cls, s):
                return 3
    log("ALL DONE")
    return 0


def sam3(cls, target):
    import teacher_v2

    teacher_v2.OUT = OUT
    teacher_v2.sam3(cls, target)
    return 0


def sched():
    log(f"START waits until {time.strftime('%m-%d %H:%M', time.localtime(SWITCH_AT))}")
    while time.time() < SWITCH_AT:
        if (OUT / "STOP").exists():
            log("STOP file")
            return 0
        time.sleep(300)
    # OPT09_FORCE=1: switch even though npalgpu01 started (its worker stopped after one SAM3 on 11-10)
    if os.environ.get("OPT09_FORCE") != "1" and any((V2_01 / "logs").glob("*.log")):
        log("tools/v2_timing.py has started on npalgpu01; no switch, exits")
        return 0
    (V2_01 / "STOP").write_text(f"switched to {HOST} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log(f"npalgpu01's Ada was not free: wrote {V2_01 / 'STOP'}; to {HOST}")
    streak = {u: 0 for u in ADAS}
    current, stalled, last = None, 0, len(done())
    while len(done()) < len(chosen()) * len(STEPS):
        if (OUT / "STOP").exists():
            log("STOP file")
            return 0
        if current and "opt_timing_09.py worker" not in (v2_timing_ssh(HOST, "pgrep -af 'opt_timing_09[.]py worker'") or "x"):
            stalled = stalled + 1 if len(done()) == last else 0
            log(f"WORKER_GONE {current} (done {len(done())})")
            current, last = None, len(done())
            if stalled >= 3:
                log("3 workers in a row without a new step; see worker.log, exits")
                return 1
        if current is None:
            text = v2_timing_ssh(HOST, "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ===; "
                                       "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
            for u in ADAS:
                row = [r for r in (text or "").split("===")[0].splitlines() if r.startswith(u)]
                free = bool(row) and int(row[0].split(",")[1]) < 1024 and u not in text.split("===")[1]
                streak[u] = streak[u] + 1 if free else 0
            ready = [u for u in ADAS if streak[u] >= 2]
            if ready:
                u = ready[0]
                v2_timing_ssh(HOST, f"cd {REPO}; CUDA_VISIBLE_DEVICES={u} setsid nohup {PY} tools/opt_timing_09.py worker "
                                    f">> {OUT}/worker.log 2>&1 < /dev/null &", timeout=30)
                current, streak[u] = u, 0
                log(f"WORKER_START {HOST} {u}")
        time.sleep(300)
    log("ALL_DONE")
    return report()


def v2_timing_ssh(host, cmd, timeout=60):
    try:
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
                            "ConnectTimeout=10", host, cmd], capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def report():
    def rows_of(path):
        return list(csv.DictReader(path.open())) if path.exists() else []

    def cell(values):
        return f"{st.mean(values):.1f}（{st.median(values):.1f}、{min(values):.1f}–{max(values):.1f}、{len(values)}）" if values else "-"

    v09 = rows_of(OUT / "times.csv")
    v01 = rows_of(V2_01 / "times.csv")
    cs01 = {}
    for r in rows_of(CS_01 / "times.csv"):
        d = CS_01 / "runs" / r["sample"] / f"{r['sample']}_{r['n']}_strokes"
        t0 = time.mktime(time.strptime(r["start"], "%Y-%m-%d %H:%M:%S"))
        cs01.setdefault(int(r["n"]), []).append(((d / "svg_to_png/iter_2000.png").stat().st_mtime -
                                                 (d / "svg_to_png/iter_0000.png").stat().st_mtime,
                                                 max(p.stat().st_mtime for p in d.iterdir()) - t0))
    lines = ["# ControlSketch と V2 の時間：npalgpu01 と npalgpu09 の RTX 6000 Ada（GPU にほかのプロセスなし）", "",
             "秒、平均（中央値、最小–最大、回数）。同じ 6 枚。V2 の最適化は SAM3 のキャッシュを使う（SAM3 は別に測った値）。"
             "ControlSketch の全体は開始から出力の最後のファイルまで。npalgpu09 の ControlSketch の動画は imageio_ffmpeg の ffmpeg 4.2.2。", "",
             "| 手法 | 何を | n | npalgpu01 | npalgpu09 |", "|---|---|---|---|---|"]
    lines.append(f"| V2 | SAM3 | - | {cell([float(r['seconds']) for r in v01 if r['step'] == 'sam3'])} | "
                 f"{cell([float(r['seconds']) for r in v09 if r['step'] == 'sam3'])} |")
    for n in NS:
        a = [r for r in v01 if r["step"] == f"T{n}"]
        b = [r for r in v09 if r["step"] == f"T{n}"]
        lines.append(f"| V2 | 2,000 iterations | {n} | {cell([float(r['loop']) for r in a])} | {cell([float(r['loop']) for r in b])} |")
        lines.append(f"| V2 | whole run | {n} | {cell([float(r['seconds']) for r in a])} | {cell([float(r['seconds']) for r in b])} |")
    for n in NS:
        b = [r for r in v09 if r["step"] == f"CS{n}"]
        lines.append(f"| ControlSketch | 2,000 iterations | {n} | {cell([x for x, _ in cs01.get(n, [])])} | "
                     f"{cell([float(r['loop']) for r in b])} |")
        lines.append(f"| ControlSketch | whole run | {n} | {cell([y for _, y in cs01.get(n, [])])} | "
                     f"{cell([float(r['whole_files']) for r in b])} |")
    hit = [r for r in v09 + v01 if r["step"].startswith("T") and r["cache_before"] != r["cache_after"]]
    lines += ["", f"V2 の最適化のうち SAM3 のキャッシュが増えた（SAM3 を自分で走らせた）回: {len(hit)}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sam3" and len(sys.argv) == 4:
        return sam3(sys.argv[2], sys.argv[3])
    if cmd in ("prepare", "sched", "worker", "report") and len(sys.argv) == 2:
        return {"prepare": prepare, "sched": sched, "worker": worker, "report": report}[cmd]()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
