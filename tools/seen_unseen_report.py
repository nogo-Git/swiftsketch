#!/usr/bin/env python3
"""The report of the Seen / Unseen large evaluation (outputs/seen_unseen_large/report.md), made at the deadline
(12/10 09:00) by a waiting process that does not need the Claude Code session (the user's request of 12/4).

Rules (outputs/seen_unseen_large/report_rules.md, the user's decisions of 12/4):
  1. methods are compared, per n, on the images that every method has (paired per image); the tables give the
     number of images per n, the n with all 800 / 600 images apart from the others, and the images per class
  2. generation times: not from the runs of the two-runs-per-GPU trial; as before, the values measured on the
     RTX 6000 Ada of npalgpu09 (outputs/swiftsketch_eval/final/summary/timing.csv)

Sketches (seed 0 for V2 and ControlSketch; SwiftSketch seeds 0 / 1 / 2), all drawn with stroke-width 5.0 at 512:
  Seen 600 (outputs/swiftsketch_eval/final/lists/heldout.txt)
     V2   the 120 of outputs/opt_compare/runs/T<n>_s0 and the 480 of v2_seen/runs/T<n>_s0 (done by the cut)
     CS   svg_<n>s of the npz (outputs/swiftsketch_data/heldout)
     SwiftSketch: the existing, scored generation directories (SEEN_GEN, tag n<n>_s<seed>_w5)
  Unseen 800 (swift/lists/unseen800.txt)
     V2   v2_unseen/runs/T<n>_s0, CS   v2_unseen/runs/KM<n>_s0 (ControlSketch, k-means; done by the cut)
     SwiftSketch: swift/gen/<model>/unseen800/s<seed> (the jobs of tools/seen_unseen_swift.py done)
  "done by the cut": v2_seen/dist/claims/<key>/done with end <= the cut (the time the report starts)
Scores: V2 / CS are rendered (cairosvg, 512, white) into R/opt/<method>/<set>/n<n>/ and scored on a GPU with
tools/swiftsketch_eval.py score (unchanged), against the same references as SwiftSketch (refs/heldout, swift/
refs/unseen800); R_out / R_elem with swiftsketch_final_summary.part_recall: Seen with HeldoutReference (the
V2 table's SAM 3), Unseen with UnseenReference (v2_unseen/sam3 + v2_unseen/runs/_semantic_cache, reframed as
the V2 runs; checked against config.npy of up to 40 runs). Top-1 / Top-3 from target_rank.
The GPU: one of my V2 GPUs (24 GB+) is reserved (dist/reserve/<uuid>; its worker ends after its run) unless a
pool GPU is free first; another user on it -> the GPU part stops after the current unit and goes elsewhere.

Commands
  wait               (npalgpu01, setsid nohup, ~/venvs/sul_cpu python) sleep until DEADLINE, then run
  run [--trial] [--only seen|unseen] [--max-hours H] [--device auto|cpu|gpu]
                     (12/8: auto = the GPU only if one is free right now, else the CPU (cpuwork, nice 10))
                     plan -> GPU scoring -> tables -> report.md, Slack at the start, at the end and on failure
                     (--trial: 4 images per class and unit, R = report_trial/, report_trial.md, no Slack)
  swift              (CPU) the SwiftSketch-only tables, Seen 600 / Unseen 800 -> swift/summary.md
  gpuwork R          (on the GPU host, mysketch_env python) render + score the units of R/plan.json
Output: outputs/seen_unseen_large/report_<YYYYmmdd_HHMM>/ (plan, sketches, scores, per_image.csv, tables),
report.md (a new file; an existing one is not overwritten: report_<stamp>.md instead)
"""

import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs/seen_unseen_large"
DIST = BASE / "v2_seen/dist"
DEADLINE = dt.datetime(2026, 12, 10, 9, 0)
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
CPU_PY = str(Path.home() / "venvs/sul_cpu/bin/python")
POOL = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
BIG = ("A6000", "RTX6000Ada", "A5000")          # 24 GB+ (the pool's model names)
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
FINAL = REPO / "outputs/swiftsketch_eval/final"
SETS = {
    "seen": dict(total=600, list=FINAL / "lists/heldout.txt", refs=REPO / "outputs/swiftsketch_eval/refs/heldout",
                 npz=REPO / "outputs/swiftsketch_data/heldout", runs=BASE / "v2_seen/runs", name="Seen 600"),
    "unseen": dict(total=800, list=BASE / "swift/lists/unseen800.txt", refs=BASE / "swift/refs/unseen800",
                   npz=BASE / "unseen_data", runs=BASE / "v2_unseen/runs", name="Unseen 800"),
}
OPT = REPO / "outputs/opt_compare"
MODELS = ("public", "ii500", "iii500", "F1", "A", "C2")
NAMES = {"public": "公開", "ii500": "(ii) 500", "iii500": "(iii) 500", "F1": "F1", "A": "A", "C2": "C2",
         "V2": "V2", "CS": "ControlSketch"}
SEEN_GEN = {
    "public": FINAL / "gen/public/heldout",
    "ii500": REPO / "outputs/swiftsketch_eval/final_3000/gen/cond_ii/heldout",
    "iii500": REPO / "outputs/swiftsketch_eval/final_3000/gen/cond_iii/heldout",
    "F1": REPO / "outputs/auto_improve/final_eval/gen/F1/heldout",
    "A": REPO / "outputs/swiftsketch_eval/final_combo/gen/cond_combo_a1_clipimage/heldout",
    "C2": REPO / "outputs/swiftsketch_eval/final_teacher_ablation/gen/cond_ii_a1_clipimage/heldout",
}
METRICS = ("F4", "P4", "R4", "Recognition", "Top1", "Top3", "DreamSim", "MS-SSIM", "R_out", "R_elem")
LOWER = {"DreamSim"}                               # lower is better
YIELD = 3
GPU_FAILED = []
EXTRA_PAIRS = []                                   # 12/10: pairs added by tools/cs_f1_cond.py report


def now():
    return dt.datetime.now().replace(microsecond=0)


def log(msg, path=None):
    line = f"{now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def rows_of(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


def slack(text):
    try:
        subprocess.run([str(REPO / "tools/notify_slack.sh"), text], timeout=60)
    except Exception:  # noqa: BLE001
        pass


def ssh(host, cmd, timeout=60):
    try:
        return subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                              capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return None


# ------------------------------------------------------------------ plan (CPU): which sketches exist by the cut
def done_keys(cut):
    out = {}
    for f in DIST.glob("claims/*/done"):
        m = re.search(r"end=(\S+ \S+)", f.read_text())
        if m and dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") <= cut:
            out[f.parent.name] = m.group(1)
    return out


def run_svg(runs, tag, n, cls, stem):
    p = runs / tag / cls / stem / f"{stem}_{n}_strokes_{tag}" / "final_svg.svg"
    return p if p.is_file() else None


def plan(R, cut, trial=False, only=None):
    done = done_keys(cut)
    opt120 = {Path(f).stem for _c, f in rows_of(OPT / "selection.txt")}
    units = {}
    for s, cfg in SETS.items():
        if only and s != only:
            continue
        rows = [(c, Path(f).stem) for c, f in rows_of(cfg["list"])]
        if trial:
            per = defaultdict(list)
            for c, stem in sorted(rows, key=lambda r: (s == "seen" and r[1] not in opt120)):   # Seen: the 120 first
                per[c].append(stem)
            rows = [(c, stem) for c, stems in per.items() for stem in stems[:4]]
        for method in ("V2", "CS"):
            for n in NS:
                items = []
                for c, stem in rows:
                    if s == "seen" and method == "CS":
                        items.append([c, stem, f"npz:{cfg['npz'] / c / (stem + '.npz')}:svg_{n}s"])
                    elif s == "seen" and stem in opt120:
                        p = run_svg(OPT / "runs", f"T{n}_s0", n, c, stem)
                        if p:
                            items.append([c, stem, str(p)])
                    else:
                        tag = f"{'T' if method == 'V2' else 'KM'}{n}_s0"
                        if s == "seen" and method == "V2" and f"{tag}__{stem}" in done or \
                                s == "unseen" and f"{tag}__{stem}" in done:
                            p = run_svg(cfg["runs"], tag, n, c, stem)
                            if p:
                                items.append([c, stem, str(p)])
                if items:
                    units[f"{method}_{s}_n{n}"] = dict(method=method, set=s, n=n, items=items)
    R.mkdir(parents=True, exist_ok=True)
    (R / "plan.json").write_text(json.dumps(dict(cut=str(cut), trial=trial, units=units), indent=0))
    return units


# ------------------------------------------------------------------ GPU part (on the GPU host)
def gpuwork(R):
    sys.path.insert(0, str(REPO / "tools"))
    from draft_tables_sam3 import other_users_on

    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    info = json.loads((R / "plan.json").read_text())
    marks = R / "marks"
    marks.mkdir(exist_ok=True)
    for name, u in info["units"].items():
        if (marks / f"{name}.done").exists() or reuse_unit(R, name, u):
            continue
        others = other_users_on(uuid)
        if others:
            log(f"YIELD other users on {uuid}: {','.join(sorted(others))} (before {name})")
            return YIELD
        gen, tag, lst = render_unit(R, name, u)
        log(f"SCORE {name} ({len(u['items'])} images) on {uuid}")
        rc = subprocess.run([PY, "tools/swiftsketch_eval.py", "score", str(gen), str(lst), str(SETS[u["set"]]["refs"]),
                             "--tags", tag], cwd=REPO).returncode
        if rc:
            raise SystemExit(f"score {name}: rc {rc}")
        (marks / f"{name}.done").write_text(f"{now()} {os.uname().nodename} {uuid}\n")
    log("GPU part done")
    return 0


def render_unit(R, name, u):
    """the PNGs (cairosvg, 512, white) and the list of a unit; (gen, tag, list)"""
    import cairosvg
    import numpy as np

    gen = R / "opt" / u["method"] / u["set"] / f"n{u['n']}"
    tag = f"n{u['n']}_s0_w5"
    for c, stem, src in u["items"]:
        png = gen / c / stem / f"{tag}.png"
        if png.exists():
            continue
        if src.startswith("npz:"):
            _, path, key = src.split(":")
            with np.load(path, allow_pickle=True) as d:
                text = str(d[key])
        else:
            text = Path(src).read_text()
        if 'width="512"' not in text or not re.search(r'stroke-width="5\.0"', text) or \
                re.search(r'stroke-width="(?!5\.0")', text):
            raise SystemExit(f"{src}: not a 512 canvas with stroke-width 5.0")
        png.parent.mkdir(parents=True, exist_ok=True)
        (png.parent / f"n{u['n']}_s0.svg").write_text(text)
        tmp = png.with_suffix(".tmp")
        tmp.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                         background_color="white"))
        tmp.replace(png)
    lst = R / "lists" / f"{name}.txt"
    lst.parent.mkdir(exist_ok=True)
    lst.write_text("".join(f"{c} {stem}.npz\n" for c, stem, _ in u["items"]))
    return gen, tag, lst


def reuse_unit(R, name, u):
    """12/8: a unit with the same sketches scored in an earlier report directory (its marks/<unit>.done, the same
    list and the same source SVGs) is copied instead of scored again; True if copied"""
    want = [list(x) for x in u["items"]]
    for old in sorted(BASE.glob("report_*/plan.json"), reverse=True):
        Ro = old.parent
        if Ro == R or "trial" in Ro.name or not (Ro / "marks" / f"{name}.done").exists():
            continue
        try:
            ou = json.loads(old.read_text())["units"].get(name)
        except (OSError, ValueError):
            continue
        if not ou or [list(x) for x in ou["items"]] != want:
            continue
        src = Ro / "opt" / u["method"] / u["set"] / f"n{u['n']}"
        dst = R / "opt" / u["method"] / u["set"] / f"n{u['n']}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        (R / "lists").mkdir(exist_ok=True)
        shutil.copy(Ro / "lists" / f"{name}.txt", R / "lists" / f"{name}.txt")
        (R / "marks").mkdir(exist_ok=True)
        (R / "marks" / f"{name}.done").write_text(f"{now()} copied from {Ro.name} "
                                                  f"({(Ro / 'marks' / f'{name}.done').read_text().strip()})\n")
        return True
    return False


CPU_THREADS, CPU_PROCS = 4, 2


def _cpu_unit(args):
    R, name, u = args
    if reuse_unit(R, name, u):
        log(f"REUSED {name}")
        return name, 0
    gen, tag, lst = render_unit(R, name, u)
    log(f"SCORE {name} ({len(u['items'])} images) on the CPU ({os.uname().nodename}, nice 10, {CPU_THREADS} threads)")
    rc = subprocess.run(["nice", "-n", "10", PY, "tools/seen_unseen_score_cpu.py", "score", str(gen), str(lst),
                         str(SETS[u["set"]]["refs"]), "--tags", tag, "--threads", str(CPU_THREADS)], cwd=REPO).returncode
    if rc == 0:
        (R / "marks" / f"{name}.done").write_text(f"{now()} {os.uname().nodename} cpu\n")
    return name, rc


def cpuwork(R):
    """(mysketch_env python, any host) render + score on the CPU the units of R/plan.json not done yet"""
    from multiprocessing import Pool
    info = json.loads((R / "plan.json").read_text())
    (R / "marks").mkdir(exist_ok=True)
    todo = [(R, k, u) for k, u in info["units"].items() if not (R / "marks" / f"{k}.done").exists()]
    with Pool(CPU_PROCS) as pool:
        bad = [(k, rc) for k, rc in pool.imap_unordered(_cpu_unit, todo) if rc]
    if bad:
        raise SystemExit(f"cpu scoring failed: {bad}")
    log("CPU part done")
    return 0


def cpu_part(R, logf):
    log(f"CPU part: {PY} tools/seen_unseen_report.py cpuwork (nice 10, {CPU_PROCS} units at a time, "
        f"{CPU_THREADS} threads each) on {os.uname().nodename}", logf)
    with open(R / "cpuwork.log", "a") as f:
        rc = subprocess.run(["nice", "-n", "10", PY, str(Path(__file__).resolve()), "cpuwork", str(R)], cwd=REPO,
                            stdout=f, stderr=f).returncode
    left = [k for k in json.loads((R / "plan.json").read_text())["units"] if not (R / "marks" / f"{k}.done").exists()]
    if rc or left:
        raise RuntimeError(f"the CPU part ended with rc {rc}, {len(left)} units left (log {R / 'cpuwork.log'})")
    return f"CPU（{os.uname().nodename}、nice 10、tools/seen_unseen_score_cpu.py。12/8 に既存の 120 枚のうち 24 枚 × n 3 つ × V2・ControlSketch の 144 件（試し）で GPU の値と比べ、差は最大 2.9e-6（Recognition）、F4・P4・R4・R_out・R_elem は差 0、CLIP の順位も一致）"


def free_big_gpu():
    """one look: a pool GPU of 24 GB+ that nobody uses and that is not reserved / vacated"""
    pool = {u: (h, model) for h, u, model, *_ in pool_rows()}
    for h in sorted({h for h, _m in pool.values()}):
        for u, (mem, procs) in scan(h).items():
            if u in pool and pool[u][1] in BIG and mem < 1024 and procs == 0 and \
                    not (DIST / "reserve" / u).exists() and not (DIST / "vacate" / u).exists():
                return u
    return None


def pool_rows():
    return [line.split() for line in POOL.read_text().splitlines() if line.strip() and not line.startswith("#")]


def scan(host):
    out = ssh(host, "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ===; "
                    "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader")
    gpus = {}
    if not out:
        return gpus
    a, _, b = out.partition("===")
    for line in a.splitlines():
        if line.startswith("GPU-"):
            u, m = [x.strip() for x in line.split(",")]
            gpus[u] = [int(m), 0]
    for line in b.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0] in gpus:
            gpus[parts[0]][1] += 1
    return gpus


def my_v2_gpus():
    """{uuid: (host, slots)} of the V2 workers of mine now running (sched.events WORKER_START, the last per GPU,
    whose worker log has not ended)"""
    out = {}
    for line in (DIST / "sched.events").read_text().splitlines():
        m = re.search(r"WORKER_START (\S+) (GPU-\S+) slots=(\d)", line)
        if m:
            out[m.group(2)] = (m.group(1), int(m.group(3)))
    return out


def gpu_part(R, logf, max_hours=6.0):
    """score the units on a GPU; returns the GPU used (host uuid) or raises"""
    pool = {u: (h, model) for h, u, model, *_ in pool_rows()}
    reserved = None
    reserved_at = 0.0
    tried_bad = set()
    t0 = time.time()
    force = os.environ.get("REPORT_GPU", "").split()      # "host uuid": that GPU, no checks (the trial)
    try:
        while time.time() - t0 < max_hours * 3600:
            hosts = sorted({h for h, _m in pool.values()})
            free = {}
            for h in hosts:
                for u, (mem, procs) in scan(h).items():
                    if u in pool and pool[u][1] in BIG and mem < 1024 and procs == 0:
                        free[u] = h
            if force:
                free = {force[1]: force[0]}
            if reserved and reserved not in free and time.time() - reserved_at > 2 * 3600:
                log(f"RELEASE {reserved}: not free in 2 h; another GPU", logf)
                (DIST / "reserve" / reserved).unlink(missing_ok=True)
                tried_bad.add(reserved)
                reserved = None
            cand = None
            if force:
                cand = force[1]
            elif reserved and reserved in free:
                cand = reserved
            else:
                for u, h in free.items():
                    if u not in tried_bad and not (DIST / "vacate" / u).exists() and \
                            (not (DIST / "reserve" / u).exists() or u == reserved):
                        cand = u
                        break
            if cand is None and reserved is None:
                mine = my_v2_gpus()
                order = sorted((u for u in mine if u in pool and pool[u][1] in BIG and u not in tried_bad),
                               key=lambda u: (mine[u][1] != 1, pool[u][1] != "A6000"))
                if order:
                    reserved = order[0]
                    reserved_at = time.time()
                    (DIST / "reserve" / reserved).touch()
                    log(f"RESERVE {pool[reserved][0]} {reserved} ({pool[reserved][1]}): its V2 worker ends after its "
                        "run, then the scoring uses it", logf)
                    with open(DIST / "sched.events", "a") as f:
                        f.write(f"{now():%m-%d %H:%M:%S} RESERVE {reserved} for the 12/10 report (tools/seen_unseen_"
                                "report.py); released when its scoring is done\n")
            if cand is None:
                time.sleep(120)
                continue
            host = free[cand]
            if reserved and cand != reserved:
                (DIST / "reserve" / reserved).unlink(missing_ok=True)
                log(f"RELEASE {reserved} (another GPU was free first)", logf)
                reserved = None
            if not reserved and not force:
                reserved = cand
                (DIST / "reserve" / cand).touch()      # keeps the V2 scheduler off it while scoring
            glog = R / f"gpuwork_{host}_{cand[4:12]}.log"
            pid = (ssh(host, f"cd {REPO} || exit 1; CUDA_VISIBLE_DEVICES={cand} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                             f"setsid nohup {PY} tools/seen_unseen_report.py gpuwork {R} >> {glog} 2>&1 < /dev/null "
                             f"& echo $!") or "").strip()
            if not pid.isdigit():
                log(f"LAUNCH_ERROR {host} {cand} {pid!r}", logf)
                tried_bad.add(cand)
                (DIST / "reserve" / cand).unlink(missing_ok=True)
                reserved = None
                continue
            log(f"GPUWORK {host} {cand} pid={pid}", logf)
            while (ssh(host, f"ps -o pid= -p {pid}") or "x").strip() == pid:
                time.sleep(60)
            units = json.loads((R / "plan.json").read_text())["units"]
            left = [n for n in units if not (R / "marks" / f"{n}.done").exists()]
            text = glog.read_text() if glog.exists() else ""
            if not left:
                log(f"GPU part done on {host} {cand}", logf)
                return f"{host} {cand} ({pool[cand][1]})"
            last = text.strip().splitlines()[-1] if text.strip() else ""
            if "YIELD" in last:
                log(f"YIELD on {cand}; {len(left)} units left; another GPU", logf)
            else:
                raise RuntimeError(f"the GPU part on {host} {cand} ended with {len(left)} units left "
                                   f"(log {glog}: {text.strip().splitlines()[-1:] if text.strip() else 'empty'})")
            tried_bad.add(cand)
            (DIST / "reserve" / cand).unlink(missing_ok=True)
            reserved = None
        raise RuntimeError(f"no GPU in {max_hours} h")
    finally:
        if reserved:
            (DIST / "reserve" / reserved).unlink(missing_ok=True)
            with open(DIST / "sched.events", "a") as f:
                f.write(f"{now():%m-%d %H:%M:%S} RELEASE {reserved} (12/10 report)\n")


# ------------------------------------------------------------------ CPU part: rows, tables
@__import__("functools").lru_cache(None)
def cpu_imports():
    sys.path.insert(0, str(REPO / "tools"))
    import numpy as np
    import swiftsketch_final_summary as fs
    from scipy.ndimage import binary_erosion, distance_transform_edt
    return np, fs, binary_erosion, distance_transform_edt


class UnseenReference:
    """outline and element contours of an Unseen image: as HeldoutReference, with the Unseen paths"""

    def __init__(self):
        np, fs, be, edt = cpu_imports()
        self.np, self.fs, self.be, self.edt = np, fs, be, edt
        self.cache = {}

    def mask(self, cls, sample):
        with self.np.load(SETS["unseen"]["npz"] / cls / f"{sample}.npz", allow_pickle=True) as d:
            return self.np.asarray(d["mask"], dtype=self.np.float32)

    def __call__(self, cls, sample):
        np, fs = self.np, self.fs
        if sample not in self.cache:
            from make_review_c2c3_figure import to_original
            mask = self.mask(cls, sample)
            fg = mask > 0
            outline = fg & ~self.be(fg, np.ones((3, 3), dtype=bool))
            near_outline = self.edt(~outline) <= fs.SIGMA
            info = json.loads((BASE / "v2_unseen/sam3" / cls / f"{sample}.json").read_text())
            masks = np.load(BASE / "v2_unseen/runs/_semantic_cache" / info["cache_hash"] /
                            f"masks_{info['segmentation_key']}.npz")
            names = list(masks["names"])
            config = fs.reframe(mask)
            contours = {}
            for name in info["n_strokes_n16"]:
                if name not in names:
                    continue
                m = to_original(masks[f"mask_{names.index(name):04d}"], config)
                edge = m & ~self.be(m, np.ones((3, 3), dtype=bool))
                contour = edge & ~near_outline
                if contour.sum() >= fs.MIN_PX:
                    contours[name] = contour
            self.cache[sample] = (outline, contours)
        return self.cache[sample]


def load_config(path):
    """config.npy without torch (its torch objects become None)"""
    import pickle
    from numpy.lib import format as npf

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.split(".")[0] == "torch":
                return lambda *a, **k: None
            return super().find_class(module, name)

    with open(path, "rb") as f:
        version = npf.read_magic(f)
        npf._read_array_header(f, version)
        return Unpickler(f).load().item()


def check_unseen_reframe(limit=40):
    """the reframing from the mask against config.npy of Unseen V2 runs; (checked, [problems])"""
    np, fs, _be, _edt = cpu_imports()
    ref = UnseenReference()
    problems, k = [], 0
    for cfgp in sorted(SETS["unseen"]["runs"].glob("T16_s0/*/*/*/config.npy"))[:limit]:
        cls, sample = cfgp.parts[-4], cfgp.parts[-3]
        config = load_config(cfgp)
        mine = fs.reframe(ref.mask(cls, sample))
        k += 1
        for key in ("original_center_x", "original_center_y", "scale_w", "scale_h"):
            theirs = config.get(key)
            if (theirs is None) != (key not in mine) or (theirs is not None and abs(theirs - mine[key]) > 1e-9):
                problems.append(f"{cls}/{sample} {key}: config {theirs}, computed {mine.get(key)}")
    return k, problems


def _rows_of_dir(args):
    gen, tag, meta, set_name, samples = args
    np, fs, _be, _edt = cpu_imports()
    ref = fs.HeldoutReference() if set_name == "seen" else UnseenReference()
    scores = fs.score_dir_rows(Path(gen), tag)
    ranks = {r["sample_id"]: int(r["target_rank"]) for r in fs.csv_rows(Path(gen) / "scores" / f"{tag}_scores.csv")}
    out = []
    for sample, item in scores.items():
        if samples is not None and sample not in samples:
            continue
        item = dict(item, sample=sample)
        item["Top1"] = float(ranks[sample] == 1)
        item["Top3"] = float(ranks[sample] <= 3)
        fs.part_recall(item, ref)
        item.update(meta, set=set_name, source=f"{gen}/scores/{tag}")
        out.append(item)
    return out


def swift_jobs(trial_samples=None):
    """(gen, tag, meta, set, samples) for every SwiftSketch directory that is there; and [missing]"""
    jobs, missing = [], []
    marks = BASE / "swift/marks"
    for m in MODELS:
        for seed in SEEDS:
            for s, gen in (("seen", SEEN_GEN[m] / f"s{seed}"), ("unseen", BASE / "swift/gen" / m / "unseen800" / f"s{seed}")):
                ok = (marks / f"gen.{m}.{seed}.done").exists() if s == "unseen" else (gen / "scores").is_dir()
                for n in NS:
                    tag = f"n{n}_s{seed}_w5"
                    if ok and (gen / "scores" / f"{tag}_perceptual.json").exists():
                        jobs.append((str(gen), tag, dict(method=m, seed=seed, n=n), s,
                                     trial_samples.get(s) if trial_samples else None))
                    else:
                        missing.append(f"{m} {s} s{seed} n{n}")
    return jobs, missing


def collect(jobs, procs=8):
    from multiprocessing import Pool
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows = []
    with Pool(procs) as pool:
        for part in pool.imap_unordered(_rows_of_dir, jobs):
            rows += part
    return rows


def fmt(v, metric):
    np, fs, _be, _edt = cpu_imports()
    return fs.fmt(v, metric) if v == v else "nan"


def mean_ok(values):
    values = [v for v in values if v == v]
    return st.mean(values) if values else float("nan")


def wilcoxon_p(diffs):
    from scipy.stats import wilcoxon
    return wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0


def index_rows(rows):
    """{(method, set, seed, n): {sample: row}}"""
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["method"], r["set"], int(r["seed"]), int(r["n"]))][r["sample"]] = r
    return idx


def class_of(set_name):
    return {Path(f).stem: c for c, f in rows_of(SETS[set_name]["list"])}


def seen_by_public(cls):
    np, fs, _be, _edt = cpu_imports()
    return cls in fs.SEEN


def tables(rows, methods_by_set, total_of, title, with_seeds=True):
    """markdown lines: per set and n, the images that every method has; seed 0 table, 3-seed mean table,
    comparisons, public-train split, classes"""
    idx = index_rows(rows)
    lines = []
    common_by = {}
    for s, methods in methods_by_set.items():
        cls_of = class_of(s)
        total = total_of[s]
        lines += [f"## {SETS[s]['name']}", ""]
        # counts per method and n
        lines += ["### 枚数（手法ごと、n ごと、乱数 0）", "",
                  "| 手法 | " + " | ".join(f"n = {n}" for n in NS) + " |", "|---|" + "---|" * len(NS)]
        for m in methods:
            lines.append(f"| {NAMES[m]} | " + " | ".join(f"{len(idx.get((m, s, 0, n), {}))}/{total}" for n in NS) + " |")
        lines.append("")
        for n in NS:
            have = [set(idx.get((m, s, 0, n), {})) for m in methods]
            common = set.intersection(*have) if have else set()
            common_by[(s, n)] = common
            complete = total > 0 and len(common) == total
            lines += [f"### n = {n}：全手法がそろった {len(common)} 枚（{f'{total} 枚すべてそろった' if complete else f'{total} 枚中、そろっていない'}）", ""]
            if not common:
                lines += ["（そろった画像がない）", ""]
                continue
            per_cls = Counter(cls_of[x] for x in common)
            lines += ["クラスごとの枚数：" + "、".join(f"{c} {per_cls.get(c, 0)}" for c in sorted(set(cls_of.values()))), ""]
            lines += ["乱数 0：", "", "| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
            for m in methods:
                vals = idx[(m, s, 0, n)]
                lines.append(f"| {NAMES[m]} | " + " | ".join(fmt(mean_ok([vals[x][k] for x in common]), k)
                                                           for k in METRICS) + " |")
            lines.append("")
            if with_seeds:
                sw = [m for m in methods if m in MODELS and all((m, s, sd, n) in idx for sd in SEEDS)]
                c3 = {x for x in common if all(x in idx[(m, s, sd, n)] for m in sw for sd in SEEDS)}
                if sw and c3:
                    lines += [f"SwiftSketch 系の 3 乱数の平均（画像ごとに乱数の平均をとってから画像の平均。{len(c3)} 枚）：", "",
                              "| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
                    for m in sw:
                        lines.append(f"| {NAMES[m]} | " + " | ".join(
                            fmt(mean_ok([mean_ok([idx[(m, s, sd, n)][x][k] for sd in SEEDS]) for x in c3]), k)
                            for k in METRICS) + " |")
                    lines.append("")
            # public-train split
            for label, pick in (("公開モデルの学習クラス", True), ("公開モデルの学習クラスでない", False)):
                sub = {x for x in common if seen_by_public(cls_of[x]) == pick}
                if not sub:
                    continue
                lines += [f"{label}（{', '.join(sorted({cls_of[x] for x in sub}))}、{len(sub)} 枚、乱数 0）：", "",
                          "| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
                for m in methods:
                    vals = idx[(m, s, 0, n)]
                    lines.append(f"| {NAMES[m]} | " + " | ".join(fmt(mean_ok([vals[x][k] for x in sub]), k)
                                                               for k in METRICS) + " |")
                lines.append("")
            # comparisons
            pairs = []
            if "V2" in methods and "CS" in methods:
                pairs.append(("V2", "CS"))
            for m in methods:
                if m in MODELS:
                    pairs += [(m, b) for b in ("V2", "CS") if b in methods]
            if not pairs and len(methods) > 1:
                pairs = [(a, "public") for a in methods if a != "public" and "public" in methods]
            # 12/8: the tests of the request of 12/2 (F1 - public, F1 - (ii) 500, (iii) 500 - (ii) 500)
            pairs += [(a, b) for a, b in (("F1", "public"), ("F1", "ii500"), ("iii500", "ii500"))
                      if a in methods and b in methods and (a, b) not in pairs]
            pairs += [(a, b) for a, b in EXTRA_PAIRS if a in methods and b in methods and (a, b) not in pairs]
            if pairs:
                lines += ["差（A − B、乱数 0、画像ごとの対応あり。平均、標準誤差、両側の Wilcoxon の符号順位検定の p）：", "",
                          "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
                for a, b in pairs:
                    cells = []
                    for k in METRICS:
                        d = [idx[(a, s, 0, n)][x][k] - idx[(b, s, 0, n)][x][k] for x in sorted(common)
                             if idx[(a, s, 0, n)][x][k] == idx[(a, s, 0, n)][x][k] and
                             idx[(b, s, 0, n)][x][k] == idx[(b, s, 0, n)][x][k]]
                        if len(d) < 2:
                            cells.append("nan")
                            continue
                        mean, se, p = st.mean(d), st.stdev(d) / math.sqrt(len(d)), wilcoxon_p(d)
                        cells.append(f"{mean:+.3f}（{se:.3f}、p {p:.2g}）")
                    lines.append(f"| {NAMES[a]} − {NAMES[b]} | " + " | ".join(cells) + " |")
                lines.append("")
    return lines, common_by


def write_csv(path, rows):
    keys = ["set", "method", "seed", "n", "class", "sample", *METRICS, "skel_px", "sketch", "source"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["set"], r["method"], r["seed"], r["n"], r["sample"])):
            w.writerow(r)


def check_opt120(rows):
    """the 120 of outputs/opt_compare (Seen, V2 / CS, seed 0): this report against FINAL/summary/opt120.csv"""
    np, fs, _be, _edt = cpu_imports()
    opt120 = {Path(f).stem for _c, f in rows_of(OPT / "selection.txt")}
    old = {(int(r["n"]), r["method"]): r for r in fs.csv_rows(FINAL / "summary/opt120.csv") if r["method"] in ("V2", "CS")}
    mism, checked = [], 0
    for m in ("V2", "CS"):
        for n in NS:
            vals = [r for r in rows if r["method"] == m and r["set"] == "seen" and int(r["n"]) == n and r["sample"] in opt120]
            if len(vals) != 120:
                continue
            for k in fs.METRICS:
                checked += 1
                mine = fs.fmt(mean_ok([float(r[k]) for r in vals]), k)
                if mine != old[(n, m)][k]:
                    mism.append(f"{m} n{n} {k}: {mine} vs {old[(n, m)][k]}")
    return checked, mism


def check_opt120_images(rows):
    """(trial) per image: V2 / CS of the Seen trial images in the 120 against FINAL/summary/per_image.csv"""
    np, fs, _be, _edt = cpu_imports()
    old = {(r["method"], int(r["n"]), r["sample"]): r for r in fs.csv_rows(FINAL / "summary/per_image.csv")
           if r["set"] == "opt120" and r["width"] == "w5" and r["seed"] == "0"}
    mism, checked = [], 0
    for r in rows:
        key = (r["method"], int(r["n"]), r["sample"])
        if r["set"] != "seen" or key not in old:
            continue
        for k in fs.METRICS:
            checked += 1
            a, b = float(r[k]), float(old[key][k])
            # DreamSim / MS-SSIM on the GPU differ by ~3e-8; CPU vs GPU (12/8) up to ~3e-6: the user's bound is 1e-4
            if not (a == b or (a != a and b != b) or abs(a - b) < 1e-4):
                mism.append(f"{key} {k}: {a} vs {b}")
    return checked, mism


def failures():
    out = []
    for where in ("attempts", "infra"):
        for p in sorted((DIST / where).glob("*")):
            out.append(f"{where}: {p.name}")
    return out


def run(trial=False, reuse=None, only=None, max_hours=6.0, device="auto"):
    """only="seen": the provisional Seen table (the request of 12/2, (c)) -> report_seen_<stamp>/, report_seen.md"""
    cut = now()
    stamp = f"{cut:%Y%m%d_%H%M}"
    kind = "trial" if trial else (only or "")
    R = Path(reuse) if reuse else BASE / ("_".join(x for x in ("report", kind, stamp) if x))
    R.mkdir(parents=True, exist_ok=True)
    logf = R / "run.log"
    log(f"START cut={cut} trial={trial} R={R} reuse={bool(reuse)}", logf)
    if reuse:   # (testing the tables) the units of an earlier run that were scored, no GPU
        units = {k: u for k, u in json.loads((R / "plan.json").read_text())["units"].items()
                 if (R / "marks" / f"{k}.done").exists()}
        gpu = "（前の回の採点を使った）"
    else:
        units = plan(R, cut, trial, only)
        log("PLAN " + ", ".join(f"{k} {len(u['items'])}" for k, u in units.items()), logf)
        try:
            # 12/8 (the user): score on the CPU when no GPU is free; auto = a GPU only if one is free right now
            # (at most 1 h on it, then the units left go to the CPU)
            gpu = None
            if device == "gpu" or (device == "auto" and free_big_gpu()):
                try:
                    gpu = gpu_part(R, logf, max_hours if device == "gpu" else 1.0)
                except Exception as e:  # noqa: BLE001
                    if device == "gpu":
                        raise
                    log(f"GPU part stopped ({e!r}); the units left go to the CPU", logf)
            if gpu is None:
                cpu = cpu_part(R, logf)
                gpu = cpu
        except Exception as e:  # noqa: BLE001 - write what can be written; the failure goes into the report
            log(f"GPU PART FAILED: {e!r}", logf)
            units = {k: u for k, u in units.items() if (R / "marks" / f"{k}.done").exists()}
            gpu = (f"**失敗（{type(e).__name__}: {e}）。採点できた単位（{', '.join(units) or 'なし'}）と "
                   "SwiftSketch 系だけで書いた**")
            GPU_FAILED.append(str(e))
    # rows
    jobs = []
    for name, u in units.items():
        jobs.append((str(R / "opt" / u["method"] / u["set"] / f"n{u['n']}"), f"n{u['n']}_s0_w5",
                     dict(method=u["method"], seed=0, n=u["n"]), u["set"], None))
    trial_samples = None
    if trial:
        trial_samples = {s: {stem for u in units.values() if u["set"] == s for _c, stem, _p in u["items"]} for s in SETS}
    sj, missing = swift_jobs(trial_samples)
    if only:
        sj = [j for j in sj if j[3] == only]
        missing = [x for x in missing if x.split()[1] == only]
    rows = collect(jobs + sj)
    write_csv(R / "per_image.csv", rows)
    log(f"ROWS {len(rows)}", logf)
    sets = [s for s in SETS if not only or s == only]
    total_of = {s: (len(trial_samples[s]) if trial else SETS[s]["total"]) for s in sets}
    methods = {s: ["V2", "CS"] + [m for m in MODELS if any(r["method"] == m and r["set"] == s for r in rows)] for s in sets}
    body, common_by = tables(rows, methods, total_of, "")
    k, problems = check_unseen_reframe() if "unseen" in sets else (0, [])
    checked, mism = check_opt120(rows) if not trial else check_opt120_images(rows)
    # done counts (all runs by the cut)
    done = done_keys(cut)
    def cnt(prefix, root):
        jobs_txt = [l.split("|") for l in (DIST / "jobs.txt").read_text().splitlines() if l.strip()]
        keys = [f"{f[1]}__{Path(f[7]).stem}" for f in jobs_txt if f[0].startswith(root) and f[1].startswith(prefix)]
        return sum(1 for x in keys if x in done), len(keys)
    timing = [r for r in csv.DictReader((FINAL / "summary/timing.csv").open())]
    head = [
        f"# Seen / Unseen 大規模評価の集計（{cut:%Y-%m-%d %H:%M} 時点{'、試し' if trial else ''}{'、' + SETS[only]['name'] + ' だけの暫定' if only else ''}）", "",
        f"`tools/seen_unseen_report.py run`（{'試し：クラスごと 4 枚' if trial else (SETS[only]['name'] + ' だけの暫定の表（12/2 の依頼の (c)、12/8 の依頼）' if only else '12/10 09:00 の締め切り')}）。"
        f"出力：`{R.relative_to(REPO)}/`（画像ごとの値は per_image.csv）。決まりは `outputs/seen_unseen_large/report_rules.md`。", "",
        "## 出典と選び方", "",
        f"- 締め切りの時点（{cut:%m/%d %H:%M}）までに済んだ run だけを使う（`v2_seen/dist/claims/<key>/done` の end）。その後に済んだ run は入れない",
        "- 手法どうしの比較は、各 n で全手法がそろった画像だけで、画像ごとの対応ありで行う（下の各表の枚数）",
        "- V2・ControlSketch は乱数 0。Seen の V2 は 120 枚（`outputs/opt_compare/runs`）と 480 枚（`v2_seen/runs`）、"
        "Seen の ControlSketch は npz の svg_<n>s、Unseen の ControlSketch は k-means 版（`v2_unseen/runs/KM<n>_s0`）",
        "- SwiftSketch 系は乱数 0 を主表、乱数 0・1・2 の平均を別表。Seen は既存の採点済みの出力（"
        + "、".join(f"{NAMES[m]} `{SEEN_GEN[m].relative_to(REPO)}`" for m in MODELS) + "）、Unseen は `swift/gen/<model>/unseen800`",
        "- どの手法も stroke-width 5.0・512 px で描いた PNG を、`tools/swiftsketch_eval.py score` と同じ手順・同じ参照で採点"
        "（CPU のときは同じ手順を device = cpu で行う `tools/seen_unseen_score_cpu.py`）。"
        f"V2・ControlSketch の採点に使った機器：{gpu}",
        "- R_out・R_elem：Seen は V2 の表の SAM 3（HeldoutReference）、Unseen は `v2_unseen/sam3` とそのキャッシュ（UnseenReference）。"
        f"Unseen の拡大の計算を V2 の run の config.npy と {k} 件突き合わせた：{'すべて一致' if not problems else '不一致 ' + str(len(problems)) + ' 件'}",
    ]
    if trial:
        head.append(f"- 確かめ（試し）：Seen の試しの画像（120 枚のうち）の V2・ControlSketch の画像ごとの値を既存の "
                    f"`outputs/swiftsketch_eval/final/summary/per_image.csv` と {checked} 項目比べた："
                    f"{'すべて一致' if not mism else '不一致 ' + str(len(mism)) + ' 件（' + '; '.join(mism[:5]) + '）'}")
    elif not only or only == "seen":
        head.append(f"- 確かめ：Seen の 120 枚（opt_compare）の V2・ControlSketch の平均を既存の `outputs/swiftsketch_eval/final/summary/opt120.csv` "
                    f"と {checked} 項目比べた：{'すべて一致' if not mism else '不一致 ' + str(len(mism)) + ' 件（' + '; '.join(mism[:5]) + '）'}")
        c2, m2 = check_opt120_images(rows)
        head.append(f"- 確かめ：同じ 120 枚の画像ごとの値を既存の `outputs/swiftsketch_eval/final/summary/per_image.csv`（GPU で採点）と "
                    f"{c2} 項目比べた（差 1e-4 未満を一致とする）：{'すべて一致' if not m2 else '不一致 ' + str(len(m2)) + ' 件（' + '; '.join(m2[:5]) + '）'}")
    head += ["", "## 終わっていない件数（締め切りの時点）", "",
             "| 対象 | 済み / 全部 |", "|---|---|"]
    for label, prefix, root in (("Seen V2（480 枚 × n 3 つ、opt_compare の 120 枚は別）", "T", "runs"),
                                ("Unseen V2", "T", "../v2_unseen"), ("Unseen ControlSketch（k-means）", "KM", "../v2_unseen")):
        if only and (root == "runs") != (only == "seen"):
            continue
        d, t = cnt(prefix, root)
        head.append(f"| {label} | {d}/{t} |")
    head.append(f"| SwiftSketch 系（モデル × 乱数 × n） | 欠け {len(missing)} 件{('：' + '、'.join(missing[:12])) if missing else ''} |")
    fails = failures()
    head += ["", f"失敗した回（`v2_seen/dist/attempts`・`infra`）：{len(fails)} 件" + (("：" + "、".join(fails[:20])) if fails else ""), ""]
    tail = ["## 生成時間（決まり 2：npalgpu09 の RTX 6000 Ada で測った値、1 台で 2 本を試した run は使わない）", "",
            "出典：`outputs/swiftsketch_eval/final/summary/timing.csv`（最終評価、この評価の run の時間は使っていない）", "",
            "V2・ControlSketch は npalgpu09 の Ada の値。npalgpu09 の値がない手法は npalgpu01 の Ada の値を注記つきで載せる。"
            "SwiftSketch は RTX 6000 Ada の値（timing.csv の gpu の欄。cond_ii・cond_iii が (ii) 500・(iii) 500。F1・A・C2 は同じネットワークで、別には測っていない）", "",
            "| 手法 | 測り方 | GPU | n | 秒 | 件数 |", "|---|---|---|---|---|---|"]
    opt09 = {r["method"] for r in timing if "npalgpu09" in r["gpu"]}
    for r in timing:
        # 12/8: only the methods of the tables (cond_ii / cond_iii of timing.csv are (ii) 500 / (iii) 500; F1・A・C2
        # have the same networks and were not timed apart)
        if "Ada" not in r["gpu"] or r["method"] not in ("V2", "CS", "public", "cond_ii", "cond_iii"):
            continue
        r = dict(r, method={"cond_ii": "ii500", "cond_iii": "iii500"}.get(r["method"], r["method"]))
        if r["method"] in ("V2", "CS"):
            if "npalgpu09" not in r["gpu"] and r["method"] in opt09:
                continue
            note = "" if "npalgpu09" in r["gpu"] else "（npalgpu09 の値がない）"
        else:
            note = ""
        tail.append(f"| {NAMES.get(r['method'], r['method'])} | {r['what']} | {r['gpu']}{note} | {r['n']} | "
                    f"{float(r['seconds']):.3g} | {r['count']} |")
    text = "\n".join(head + body + tail) + "\n"
    (R / "report.md").write_text(text)
    target = BASE / ("report_trial.md" if trial else (f"report_{only}.md" if only else "report.md"))
    if target.exists():
        target = target.with_name(f"{target.stem}_{stamp}.md")
    target.write_text(text)
    log(f"WROTE {target}", logf)
    return target, R, common_by, total_of


def swift_only():
    """the SwiftSketch-only tables, Seen 600 / Unseen 800 -> swift/summary.md (CPU)"""
    sj, missing = swift_jobs()
    rows = collect(sj)
    write_csv(BASE / "swift/per_image.csv", rows)
    methods = {s: [m for m in MODELS if any(r["method"] == m and r["set"] == s for r in rows)] for s in SETS}
    body, _ = tables(rows, methods, {s: SETS[s]["total"] for s in SETS}, "")
    text = "\n".join(["# SwiftSketch 系だけの表（Seen 600 / Unseen 800）", "",
                      f"`tools/seen_unseen_report.py swift`（{now():%Y-%m-%d %H:%M}）。画像ごとの値は `swift/per_image.csv`。"
                      "差は各モデル − 公開（乱数 0、画像ごとの対応あり）。", "",
                      f"欠け：{len(missing)} 件" + (("（" + "、".join(missing) + "）") if missing else ""), ""] + body) + "\n"
    (BASE / "swift/summary.md").write_text(text)
    print(text)


def wait():
    pidf = BASE / "report_wait.pid"
    scope = next((l.split("/")[-1] for l in Path("/proc/self/cgroup").read_text().splitlines() if "session-" in l), "?")
    pidf.write_text(f"host={os.uname().nodename} pid={os.getpid()} {scope} started={now():%m/%d_%H:%M} "
                    f"tools/seen_unseen_report.py wait (until {DEADLINE:%m/%d %H:%M})\n")
    log(f"WAIT until {DEADLINE} (pid {os.getpid()})", BASE / "report_wait.log")
    while now() < DEADLINE:
        time.sleep(min(600, max(1, (DEADLINE - now()).total_seconds())))
    slack(f"[大規模評価] 12/10 09:00：集計を始めました（tools/seen_unseen_report.py、{os.uname().nodename} PID {os.getpid()}）")
    try:
        target, R, common_by, total_of = run()
        summary = "、".join(f"{s} n{n} {len(c)}/{total_of[s]}" for (s, n), c in sorted(common_by.items()))
        warn = f"。ただし V2・ControlSketch の採点に失敗（{GPU_FAILED[0][:150]}）、採点できた分だけ" if GPU_FAILED else ""
        slack(f"[大規模評価] 集計が終わりました：{target.relative_to(REPO)}（全手法がそろった枚数：{summary}）{warn}")
        log(f"DONE {target}", BASE / "report_wait.log")
    except BaseException as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        log("FAILED " + msg + "\n" + traceback.format_exc(), BASE / "report_wait.log")
        slack(f"[大規模評価] 12/10 の集計に失敗しました：{msg[:300]}（ログ：outputs/seen_unseen_large/report_wait.log）")
        raise
    finally:
        pidf.unlink(missing_ok=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "wait":
        wait()
    elif cmd == "run":
        run(trial="--trial" in sys.argv,
            reuse=sys.argv[sys.argv.index("--reuse") + 1] if "--reuse" in sys.argv else None,
            only=sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None,
            max_hours=float(sys.argv[sys.argv.index("--max-hours") + 1]) if "--max-hours" in sys.argv else 6.0,
            device=sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "auto")
    elif cmd == "swift":
        swift_only()
    elif cmd == "cpuwork":
        sys.exit(cpuwork(Path(sys.argv[2])))
    elif cmd == "gpuwork":
        sys.exit(gpuwork(Path(sys.argv[2])))
    else:
        raise SystemExit(__doc__)
