"""F1cs: the refinement improvement of F1 (the element-split chamfer) on the ControlSketch teacher.

The user's request of 12/10: to compare the teachers with the improvement on both sides, train the refinement of
(ii) 500 exactly as F1 (= E3 10K of the auto-improvement loop, outputs/auto_improve/runs/it06_P_E3_10k) was trained
on top of (iii) 500, and evaluate it on Seen 600 and Unseen 800 as the 12/10 aggregation.

Training (one job, GPU: an A5000, micro-batch 8 x 4 = batch 32; the user's answer of 12/10: the refinement network
has no batch-statistics layer, so the same training as F1 (micro-batch 16 x 2 on the RTX 6000 Ada); as the 11/5
refinement trained on an A5000 with 8 x 4. Not moved to another model during the training, even if a 48 GB GPU frees)
    the command of F1 (outputs/auto_improve/jobs/done/45_it06_P_E3_10k.json through
    tools/auto_improve/train_job.sh, both read, not changed), with the teacher-side inputs of (ii) 500
    (outputs/swiftsketch_runs_3000/cond_ii/refine/args.json):
        module      autoimp.train_refine_chamfer (unchanged; the code is older than the F1 training)
        list        outputs/swiftsketch_data/lists/cs_3000_same_as_v2.txt   (F1: v2_3000_final.txt, the same rows)
        data_root   outputs/swiftsketch_data/cs_teacher                     (F1: v2_teacher_3000_final)
        cache       outputs/swiftsketch_runs_3000/cond_ii/diffusion          (F1: cond_iii/diffusion)
        points      outputs/swiftsketch_runs_3000/cond_ii/refine/diffusion_points.pt   (F1: cond_iii/...)
        init        outputs/swiftsketch_runs_3000/cond_ii/refine/model000010000.pt     (F1: cond_iii/...)
        allowed     micro_batch 8 (F1: 16) and so 4 accumulations instead of 2 (the user, 12/10)
        the same    --lr 5e-6 --chamfer 0.5 --chamfer_elem v2_3000_final --chamfer_tau 0.15, 10,000 steps,
                    batch 32, keys 16/24/32, contour_and_attn, seed 20 (default), LPIPS 0.2, save every 1,000;
                    the element contours (SAM 3 masks of the same 3,000 images, looked up by class/file)
    after the training: OUT/args_check.md, every key of args.json against F1's
Evaluation (GPU): ncond.generate_n with the diffusion of (ii) 500 (cond_ii/milestones/model000010000.pt) and the new
    refinement, as tools/swiftsketch_final_eval.py gen (guidance 2.5 default, batch 24, the 224 canvas, every sketch
    drawn again with stroke-width 5.0 at 512, scored with tools/swiftsketch_eval.py score):
        seen     the hold-out 600 (outputs/swiftsketch_eval/final/lists/heldout.txt, features
                 outputs/swiftsketch_data/heldout, references outputs/swiftsketch_eval/refs/heldout)
        unseen   the Unseen 800 (outputs/seen_unseen_large/swift/{lists/unseen800.txt, data_unseen800, refs/unseen800})
    n 16 / 24 / 32 x seeds 0 / 1 / 2; seed 0, n = 16 of both sets first (the user, 12/10: a provisional n = 16 table
    before the seminar of 12/11; ncond.generate_n seeds every (seed, n) by itself, so the order changes nothing).
    Output OUT/gen/<set>/s<seed>/<class>/<sample>/n<n>_s<seed>{.svg,_w5.png}
Report (CPU): rows of F1cs by tools/seen_unseen_report.py's functions (R_out, R_elem, Top-1 / Top-3), the other
    methods from the 12/10 aggregation (outputs/seen_unseen_large/report_20261210_0900/per_image.csv), the tables of
    report.md and the differences F1cs - (ii) 500 and F1 - F1cs -> OUT/report.md

GPU rules (12/10): one GPU for this; together with the V2 runs at most 11 GPUs of mine (dist/reserve counts); only
the pool of the one-image check; a scan every 5 min; another user on the GPU: the job yields after its current step /
batch (exit 3) and goes back to the queue; a job with no progress in its log for 90 min is killed (its recorded pid)
and goes back to the queue. Training resumes from its checkpoints, generation from its finished batches.

    python3 tools/cs_f1_cond.py sched            (npalgpu01, ssh + setsid nohup)
    CUDA_VISIBLE_DEVICES=<uuid> python tools/cs_f1_cond.py worker
    python3 tools/cs_f1_cond.py jobs | report
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/cs_f1"
BASE = REPO / "outputs/seen_unseen_large"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
D = REPO / "outputs/swiftsketch_data"
R3 = REPO / "outputs/swiftsketch_runs_3000"
F1_RUN = REPO / "outputs/auto_improve/runs/it06_P_E3_10k"
SAVE = OUT / "runs/F1cs"
SPEC = {"diffusion": str(R3 / "cond_ii/milestones/model000010000.pt"), "refine": str(SAVE / "model000010000.pt"),
        "cut_from": 0, "note": "F1cs: (ii) 500 diffusion + refine (ii) 10K + chamfer 0.5 elem tau 0.15, 10K more steps "
                               "(as F1 = E3 10K on the (iii) side; SAM 3 element contours in training)"}
STEPS = 10000
SETS = {
    "seen": dict(list=REPO / "outputs/swiftsketch_eval/final/lists/heldout.txt", data=D / "heldout",
                 refs=REPO / "outputs/swiftsketch_eval/refs/heldout"),
    "unseen": dict(list=BASE / "swift/lists/unseen800.txt", data=BASE / "swift/data_unseen800",
                   refs=BASE / "swift/refs/unseen800"),
}
GEN_DIR = {"seen": "heldout", "unseen": "unseen800"}
NS, SEEDS = (16, 24, 32), (0, 1, 2)
YIELD = 3
BIG = ("A6000", "RTX6000Ada", "A5000")
TRAIN_GPUS = ("A5000",)                       # the user, 12/10: the A5000 (micro-batch 8), the same model to the end


def jobs():
    """GPU jobs: the training, then generation only (g.<set>.<seed>.<ns>); the scoring is CPU (score_jobs)."""
    return (["train", "g.seen.0.16", "g.unseen.0.16", "g.seen.0.24-32", "g.unseen.0.24-32"]
            + [f"g.{s}.{seed}.16-24-32" for seed in SEEDS[1:] for s in ("seen", "unseen")])


def score_jobs():
    """CPU scoring units s.<set>.<seed>.<n> (the user's request of 12/10 evening: score on the CPU with
    tools/seen_unseen_score_cpu.py, as 12/8), each after its generation job"""
    out = []
    for j in jobs()[1:]:
        _, set_name, seed, ns = j.split(".")
        out += [(f"s.{set_name}.{seed}.{n}", j) for n in ns.split("-")]
    return out


def score_paths(name):
    _, set_name, seed, n = name.split(".")
    gen_dir = OUT / "gen" / GEN_DIR[set_name] / f"s{seed}"
    tag = f"n{n}_s{seed}_w5"
    return gen_dir, tag, gen_dir / "scores" / f"{tag}_perceptual.json"


def train_cmd(micro):
    return [PY, "-m", "autoimp.train_refine_chamfer", "--save_dir", str(SAVE),
            "--list", str(D / "lists/cs_3000_same_as_v2.txt"), "--data_root", str(D / "cs_teacher"),
            "--keys", "svg_16s", "svg_24s", "svg_32s", "--n_values", "16", "24", "32", "--sort_by", "contour_and_attn",
            "--micro_batch", str(micro), "--batch_size", "32", "--save_interval", "1000", "--keep_last", "2",
            "--yield_every", "50", "--loss_every", "50", "--lr", "2e-5",
            "--cache_path_dir", str(R3 / "cond_ii/diffusion"),
            "--init_checkpoint", str(R3 / "cond_ii/refine/model000010000.pt"), "--num_steps", str(STEPS),
            "--points", str(R3 / "cond_ii/refine/diffusion_points.pt"), "--lr", "5e-6", "--chamfer", "0.5",
            "--chamfer_elem", "v2_3000_final", "--chamfer_tau", "0.15"]


EXPECTED_DIFF = {  # keys that differ from F1 by the request (the teacher side) or by the output place
    "save_dir", "list", "data_root", "cache_path_dir", "points", "init_checkpoint"}
ALLOWED_DIFF = {"micro_batch"}  # the user, 12/10: the A5000 (8 x 4 instead of 16 x 2)


def args_check():
    mine, f1 = json.loads((SAVE / "args.json").read_text()), json.loads((F1_RUN / "args.json").read_text())
    lines = ["# F1cs の学習の引数と F1（E3 10K）の比較", "",
             f"`{SAVE / 'args.json'}` と `{F1_RUN / 'args.json'}`（{time.strftime('%Y-%m-%d %H:%M')}）", "",
             "| 項目 | F1 | F1cs | 依頼どおりの違いか |", "|---|---|---|---|"]
    unexpected = []
    for k in sorted(set(mine) | set(f1)):
        if mine.get(k) != f1.get(k):
            ok = k in EXPECTED_DIFF or k in ALLOWED_DIFF
            if not ok:
                unexpected.append(k)
            why = ("はい（教師の側・出力先）" if k in EXPECTED_DIFF else
                   "はい（許可した違い：A5000 で 8 × 4 回、12/10 のユーザーの返事）" if k in ALLOWED_DIFF else "**いいえ**")
            lines.append(f"| {k} | {f1.get(k)} | {mine.get(k)} | {why} |")
    same = sum(1 for k in set(mine) & set(f1) if mine[k] == f1[k])
    lines += ["", f"同じ値の項目：{same} 個。", "",
              f"依頼にない違い：{', '.join(unexpected) if unexpected else 'なし'}"]
    (OUT / "args_check.md").write_text("\n".join(lines) + "\n")
    return unexpected


def train(base):
    name = base.gpu_name()
    if "A5000" not in name:
        raise SystemExit(f"the training runs on an A5000 to the end (the user, 12/10), not {name}")
    SAVE.mkdir(parents=True, exist_ok=True)
    code = {p: subprocess.run(["sha256sum", str(REPO / p)], capture_output=True, text=True).stdout.split()[0]
            for p in ("SwiftSketch/autoimp/train_refine_chamfer.py", "SwiftSketch/ncond/train_refine_n.py",
                      "SwiftSketch/ncond/train_n.py", "tools/points_weight.py")}
    with open(OUT / "train_sessions.jsonl", "a") as f:
        f.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename,
                            "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "model": name, "code_sha256": code}) + "\n")
    base.run(train_cmd(8), base.SS)
    if not (SAVE / f"model{STEPS:09d}.pt").exists():
        raise SystemExit(f"no model{STEPS:09d}.pt after the training")
    (OUT / "final.json").write_text(json.dumps(SPEC, indent=2) + "\n")
    unexpected = args_check()
    if unexpected:
        raise SystemExit(f"args.json differs from F1 beyond the request: {unexpected} (OUT/args_check.md)")


def rows(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


def gen(base, set_name, seed, ns=NS):
    s = SETS[set_name]
    out = OUT / "gen" / GEN_DIR[set_name] / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "generation.json"
    before = len(json.loads(rec.read_text())["batches"]) if rec.exists() else 0
    base.run([PY, "-m", "ncond.generate_n", "--model", SPEC["diffusion"], "--refine", SPEC["refine"],
              "--cut_from", SPEC["cut_from"], "--list", s["list"], "--data_root", s["data"],
              "--n", *ns, "--seeds", seed, "--batch", 24, "--out", out], base.SS)
    record = json.loads(rec.read_text())
    if len(record["batches"]) > before:
        record.setdefault("gpus", []).append({"batches_from": before, "host": os.uname().nodename,
                                              "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "model": base.gpu_name()})
        rec.write_text(json.dumps(record, indent=1))
    for tag in [f"n{n}_s{seed}" for n in ns]:
        base.redraw(out, rows(s["list"]), tag)
    # the scoring: on the CPU by the scheduler (score_jobs), the user's request of 12/10 evening


def worker():
    sys.path.insert(0, str(REPO / "tools"))
    import swiftsketch_final_eval as base

    marks, failed = OUT / "marks", OUT / "failed"
    for d in (marks, failed):
        d.mkdir(parents=True, exist_ok=True)
    while True:
        if (OUT / "STOP").exists():
            base.log("STOP file")
            return 0
        todo = [j for j in jobs() if not (marks / f"{j}.done").exists() and not (failed / j).exists()]
        if not todo:
            base.log("ALL DONE")
            return 0
        job = todo[0]
        if job != "train" and not (marks / "train.done").exists():
            base.log("the training is not done")
            return 0
        base.log(f"JOB {job}")
        (OUT / "current_job").write_text(job + "\n")
        try:
            base.check_gpu()
            if job == "train":
                train(base)
            else:
                _, set_name, seed, ns = job.split(".")
                base.log(f"GPU {base.gpu_name()} batch 24 (unchanged: ncond.generate_n draws the noise of a batch "
                         "from one stream per (seed, n), so another batch size would give other noise per image)")
                gen(base, set_name, int(seed), tuple(int(n) for n in ns.split("-")))
            (marks / f"{job}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            base.log(f"DONE {job}")
        except SystemExit as e:
            if e.code != YIELD:
                (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e.code}\n")
                base.log(f"FAILED {job}: {e.code}")
            raise
        except Exception as e:
            (failed / job).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e!r}\n")
            base.log(f"FAILED {job}: {e!r}")
            raise


# ---------------------------------------------------------------- scheduler (system python, npalgpu01)
POOL = REPO / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
RESERVE = BASE / "v2_seen/dist/reserve"
LOCK = BASE / "gpu.lock"
INTERVAL, STREAK, MAX_TOTAL, STALL = 300, 2, 11, 90 * 60
CPU_SLOTS, CPU_THREADS = 2, 4                 # as 12/8: two units at a time, 4 threads, nice 10
ME = os.environ.get("USER", "takei")
CPU_PY = str(Path.home() / "venvs/sul_cpu/bin/python")


def now():
    return time.strftime("%m-%d %H:%M:%S")


def event(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(OUT / "events.txt", "a") as f:
        f.write(line + "\n")
    if any(msg.startswith(k) for k in ("START", "WORKER_END", "STALL", "ALL DONE", "SHARED", "LAUNCH_ERROR", "REPORT",
                                       "FAILED", "CPU_SCORE", "OOM")):
        try:
            subprocess.run([str(REPO / "tools/notify_slack.sh"), f"[F1cs] {msg}"], timeout=60,
                           capture_output=True)
        except Exception:
            pass


def cpu_scores():
    """the running CPU scoring units {name: pid} (OUT/cpu/<name>.pid, on this host); a finished one without its
    perceptual file is a failure"""
    running = {}
    (OUT / "cpu").mkdir(parents=True, exist_ok=True)
    for f in sorted((OUT / "cpu").glob("s.*.pid")):
        nm, pid = f.name[:-4], int(f.read_text().split()[0])
        try:
            os.waitpid(pid, os.WNOHANG)          # reap our own child
        except ChildProcessError:
            pass
        try:
            alive = Path(f"/proc/{pid}/cmdline").read_bytes().find(b"seen_unseen_score_cpu") >= 0
        except OSError:
            alive = False
        if alive:
            running[nm] = pid
            continue
        f.unlink()
        if score_paths(nm)[2].exists():
            event(f"CPU_SCORE done {nm} pid={pid}")
        else:
            (OUT / "failed").mkdir(parents=True, exist_ok=True)
            (OUT / "failed" / nm).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} CPU scoring pid {pid} ended "
                                             f"without {score_paths(nm)[2].name} (log outputs/cs_f1/cpu/{nm}.log)\n")
            event(f"FAILED {nm} (CPU scoring pid {pid})")
    return running


def sched():
    import fcntl

    sys.path.insert(0, str(REPO / "tools"))
    import seen_unseen_swift as sw

    pool = [line.split() for line in POOL.read_text().splitlines() if line.strip() and not line.startswith("#")]
    hosts = sorted({h for h, *_ in pool})
    streak, peak = {}, {}
    state = OUT / "worker.run"
    models = dict((u, m) for _h, u, m, *_ in pool)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    event(f"SCHEDULER start pid={os.getpid()} max_total={MAX_TOTAL} streak={STREAK}")
    while True:
        if (OUT / "STOP").exists():
            event("STOP file; scheduler exits (a running worker finishes its job)")
            return
        marks = OUT / "marks"
        left = [j for j in jobs() if not (marks / f"{j}.done").exists() and not (OUT / "failed" / j).exists()]
        gpus = sw.scan(hosts)
        alive = False
        if state.exists():
            host, pid, uuid, log = state.read_text().split()[:4]
            alive = (sw.ssh(host, f"ps -o user= -p {pid}") or "").strip() == ME
            if alive:
                others = gpus.get(uuid, [0, set()])[1] - {ME}
                if others:
                    event(f"SHARED {host} {uuid} {','.join(sorted(others))} (the worker yields after its current step)")
                try:
                    idle = time.time() - Path(log).stat().st_mtime
                except OSError:
                    idle = 0
                if idle > STALL:
                    sw.ssh(host, f"kill {pid}")
                    event(f"STALL {host} pid={pid}: no output for {idle / 60:.0f} min; killed, back to the queue")
            else:
                event(f"WORKER_END {host} pid={pid} ({(OUT / 'current_job').read_text().strip() if (OUT / 'current_job').exists() else '?'}; "
                      f"GPU memory peak seen by the scans {peak.pop(uuid, 0)} MiB)")
                state.unlink()
                (RESERVE / uuid).unlink(missing_ok=True)
        if (OUT / "failed").is_dir() and any((OUT / "failed").glob("*")):
            event("FAILED: " + " ".join(p.name for p in (OUT / "failed").glob("*")) + "; scheduler exits")
            return
        cpu_running = cpu_scores()
        if alive:
            used = gpus.get(uuid, [0, set()])[0] or 0
            if used > peak.get(uuid, 0):
                peak[uuid] = used
        scores_left = [nm for nm, _g in score_jobs() if not score_paths(nm)[2].exists()]
        if not left and not alive and not scores_left and not cpu_running:
            event("ALL DONE")
            return
        for h, u, *_ in pool:
            used, owners = gpus.get(u, [None, {"?"}])
            free = used is not None and used < 1024 and not owners and not (RESERVE / u).exists()
            streak[u] = streak.get(u, 0) + 1 if free else 0
        mine = {u for u, (_m, o) in gpus.items() if ME in o} | {p.name for p in RESERVE.glob("GPU-*")}
        if not alive and left and len(mine) < MAX_TOTAL:
            want = TRAIN_GPUS if left[0] == "train" else BIG + ("A4000",)  # 12/10 evening: any passing GPU
            with open(LOCK, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for h, u, m, *_ in sorted(pool, key=lambda r: (r[2] == "A4000", r[2] not in TRAIN_GPUS, r[0])):
                    if m not in want or streak.get(u, 0) < STREAK:
                        continue
                    if sw.recent_v2_start(u) or not sw.still_free(h, u):
                        streak[u] = 0
                        continue
                    (RESERVE / u).touch()   # the V2 scheduler leaves a reserved GPU alone (and counts it as mine)
                    log = OUT / "logs" / f"{h}_{u[4:12]}_{int(time.time())}.log"
                    pid = (sw.ssh(h, f"cd {REPO} || exit 1; CUDA_VISIBLE_DEVICES={u} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                                     f"setsid nohup {PY} tools/cs_f1_cond.py worker "
                                     f">> {log} 2>&1 < /dev/null & echo $!") or "").strip()
                    if pid.isdigit():
                        state.write_text(f"{h} {pid} {u} {log}\n")
                        event(f"START {h} {u} {m} pid={pid} (my GPUs {len(mine) + 1}/{MAX_TOTAL}, next {left[0]}, "
                              f"jobs left {len(left)})")
                        streak[u] = 0
                    else:
                        (RESERVE / u).unlink(missing_ok=True)
                        event(f"LAUNCH_ERROR {h} {u} {pid!r}")
                    break
        # CPU scoring of the generated units (two at a time)
        for nm, g in score_jobs():
            if len(cpu_running) >= CPU_SLOTS:
                break
            gen_dir, tag, done_file = score_paths(nm)
            if (marks / f"{g}.done").exists() and not done_file.exists() and nm not in cpu_running \
                    and not (OUT / "failed" / nm).exists():
                set_name = nm.split(".")[1]
                s = SETS[set_name]
                cmd = ["nice", "-n", "10", "python3", str(REPO / "tools/seen_unseen_score_cpu.py"), "score", str(gen_dir),
                       str(s["list"]), str(s["refs"]), "--tags", tag, "--threads", str(CPU_THREADS)]
                proc = subprocess.Popen(cmd, cwd=REPO, stdout=open(OUT / "cpu" / f"{nm}.log", "a"),
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                (OUT / "cpu" / f"{nm}.pid").write_text(f"{proc.pid}\n")
                cpu_running[nm] = proc.pid
                event(f"CPU_SCORE start {nm} pid={proc.pid} (nice 10, {CPU_THREADS} threads, tag {tag})")
        for name, sets_ in (("report_n16_seen", ("seen",)), ("report_n16", ("seen", "unseen"))):
            if all(score_paths(f"s.{x}.0.16")[2].exists() for x in sets_) and not (OUT / f"{name}.started").exists():
                (OUT / f"{name}.started").write_text(now() + "\n")
                subprocess.Popen(["nice", "-n", "10", CPU_PY, str(Path(__file__).resolve()), "provisional", *sets_],
                                 cwd=REPO, stdout=open(OUT / f"{name}.log", "a"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, OMP_NUM_THREADS="1"), start_new_session=True)
                event(f"REPORT_N16 started ({' and '.join(sets_)}, seed 0, n = 16) -> outputs/cs_f1/{name}.md")
        done = sum(1 for j in jobs() if (marks / f"{j}.done").exists())
        sdone = sum(1 for nm, _g in score_jobs() if score_paths(nm)[2].exists())
        (OUT / "STATUS").write_text(f"{now()} gpu_jobs={done}/{len(jobs())} worker={'yes' if state.exists() else 'no'} "
                                    f"next={left[0] if left else '-'} cpu_scores={sdone}/{len(score_jobs())} "
                                    f"cpu_running={','.join(cpu_running) or '-'}\n")
        time.sleep(INTERVAL)


# ---------------------------------------------------------------- the 21:00 insurance (CPU generation)
FALLBACK_AT = "2026-12-10 21:00"


def gpu_unseen16():
    """'done' / 'running' / '' for the GPU generation of g.unseen.0.16"""
    if (OUT / "marks/g.unseen.0.16.done").exists():
        return "done"
    if (OUT / "worker.run").exists() and (OUT / "current_job").exists() \
            and (OUT / "current_job").read_text().strip() == "g.unseen.0.16":
        return "running"
    return ""


def fallback(now_=False):
    """the user's request of 12/10 evening: at 21:00, if the Unseen n = 16, seed 0 generation has not started on a GPU,
    generate it on the CPU of this host (npalgpu01; nice 10 by the caller, 4 threads, batch 24) into OUT/gen_cpu, score
    it on the CPU and write the provisional n = 16 table marked as CPU-generated (report_n16_cpu_unseen.md). The GPU
    route goes on in parallel (the scheduler); its report_n16.md is the real one. Slack at 21:00 either way."""
    sys.path.insert(0, str(REPO / "tools"))
    import swiftsketch_final_eval as base

    def note(msg):
        event(msg)
        try:
            subprocess.run([str(REPO / "tools/notify_slack.sh"), f"[F1cs] {msg}"], timeout=60, capture_output=True)
        except Exception:
            pass

    at = time.mktime(time.strptime(FALLBACK_AT, "%Y-%m-%d %H:%M"))
    if not now_:
        event(f"FALLBACK_WAIT pid={os.getpid()} until {FALLBACK_AT}")
    while not now_ and time.time() < at:
        time.sleep(min(60, max(1, at - time.time())))
    state = "" if now_ else gpu_unseen16()
    if state:
        note(f"21:00 の保険：Unseen n = 16・乱数 0 の生成は GPU で{'済み' if state == 'done' else '実行中'}なので CPU には"
             f"切り替えない。暫定の表（Seen と Unseen）は GPU の生成と CPU の採点（約 35 分）のあと "
             f"outputs/cs_f1/report_n16.md")
        return 0
    s = SETS["unseen"]
    out = OUT / "gen_cpu" / GEN_DIR["unseen"] / "s0"
    out.mkdir(parents=True, exist_ok=True)
    eta = time.strftime("%H:%M", time.localtime(time.time() + 70 * 60))
    note(("ユーザーの依頼（12/10 18 時）で、21:00 を待たずに Unseen n = 16・乱数 0 を npalgpu01 の CPU で生成を始める" if now_ else
          "21:00 の保険：Unseen n = 16・乱数 0 の生成が GPU で始まっていないので、npalgpu01 の CPU で生成を始める") +
         f"（nice 10、4 スレッド、batch 24、outputs/cs_f1/gen_cpu/）。見込み：生成 約 20 分、CPU の採点 約 35 分、"
         f"暫定の表（F1cs の Unseen は CPU で生成した値）{eta} ごろ。GPU が空けば GPU の生成も並行して進め、本番は GPU の値")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log = open(OUT / "cpu" / "gen_cpu.unseen.0.16.log", "a")
    rc = subprocess.run([PY, str(REPO / "tools/cs_f1_cpu_gen.py"), "--threads", "4", "--model", SPEC["diffusion"],
                         "--refine", SPEC["refine"], "--cut_from", "0", "--list", str(s["list"]), "--data_root",
                         str(s["data"]), "--n", "16", "--seeds", "0", "--batch", "24", "--out", str(out)],
                        cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        note(f"FALLBACK FAILED gen_cpu.unseen.0.16 rc={rc} (outputs/cs_f1/cpu/gen_cpu.unseen.0.16.log)")
        return 1
    base.redraw(out, rows(s["list"]), "n16_s0")
    event("FALLBACK generation done (CPU, 800 images); CPU scoring")
    rc = subprocess.run(["python3", str(REPO / "tools/seen_unseen_score_cpu.py"), "score", str(out), str(s["list"]),
                         str(s["refs"]), "--tags", "n16_s0_w5", "--threads", "4"], cwd=REPO, stdout=log,
                        stderr=subprocess.STDOUT).returncode
    if rc:
        note(f"FALLBACK FAILED score of gen_cpu.unseen.0.16 rc={rc} (outputs/cs_f1/cpu/gen_cpu.unseen.0.16.log)")
        return 1
    rc = subprocess.run([CPU_PY, str(Path(__file__).resolve()), "provisional-cpu"], cwd=REPO, stdout=log,
                        stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1")).returncode
    note(f"FALLBACK REPORT_N16 (F1cs の Unseen は CPU で生成した暫定の値) -> outputs/cs_f1/report_n16_cpu_unseen.md rc={rc}")
    return rc


# ---------------------------------------------------------------- the rest on the CPU (the user, 12/10 22:40)
SETS_NAME = {"seen": "Seen", "unseen": "Unseen"}
CPU_ORDER = ([(s, 0, n) for n in (24, 32) for s in ("seen", "unseen")]
             + [(s, seed, 16) for seed in (1, 2) for s in ("seen", "unseen")]
             + [(s, seed, n) for seed in (1, 2) for n in (24, 32) for s in ("seen", "unseen")])
SLACK_AT = "2026-12-11 08:00"


def cpu_chain():
    """the user's request of 12/10 22:40: the rest of F1cs on the CPU of npalgpu01 (nice 10 by the caller, 4 threads,
    batch 24) into OUT/gen_cpu, one unit (set, seed, n) after another in CPU_ORDER; the scoring of a unit runs while
    the next one is generated. After seed 0's n = 24 and 32 (both sets): report_cpu_n16_24_32.md; at the end
    report_cpu_all.md; at 8:00 of 12/11 a short Slack of what is done. A unit already scored from the GPU generation is
    skipped. The GPU scheduler goes on; its values are the real ones."""
    import threading
    sys.path.insert(0, str(REPO / "tools"))
    import swiftsketch_final_eval as base

    def slack(msg):
        event(msg)
        try:
            subprocess.run([str(REPO / "tools/notify_slack.sh"), f"[F1cs] {msg}"], timeout=60, capture_output=True)
        except Exception:
            pass

    done_units = []

    def morning():
        at = time.mktime(time.strptime(SLACK_AT, "%Y-%m-%d %H:%M"))
        while time.time() < at:
            time.sleep(min(60, max(1, at - time.time())))
        left = [u for u in CPU_ORDER if f"{u[0]}.{u[1]}.{u[2]}" not in done_units]
        reps = [x.name for x in sorted(OUT.glob("report_*.md"))]
        slack(f"8:00：CPU の残り {len(CPU_ORDER)} 単位のうち {len(CPU_ORDER) - len(left)} 単位が済み"
              f"（{', '.join(done_units) or 'なし'}）。残り {', '.join(f'{a}.{b}.{c}' for a, b, c in left) or 'なし'}。"
              f"表：{', '.join(reps)}（outputs/cs_f1/）。GPU：{(OUT / 'STATUS').read_text().strip()}")

    threading.Thread(target=morning, daemon=False).start()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    event(f"CPU_CHAIN start pid={os.getpid()} units {len(CPU_ORDER)}: " + " ".join(f"{a}.{b}.{c}" for a, b, c in CPU_ORDER))
    scoring = None   # (unit name, Popen)

    def finish_scoring():
        nonlocal scoring
        if scoring is None:
            return True
        nm, proc = scoring
        rc = proc.wait()
        scoring = None
        if rc:
            slack(f"CPU_CHAIN FAILED score {nm} rc={rc} (outputs/cs_f1/cpu/cpu.{nm}.log)")
            return False
        done_units.append(nm)
        event(f"CPU_CHAIN scored {nm}")
        if all(u in done_units or gpu_scored(*u.split(".")) for u in ("seen.0.24", "seen.0.32", "unseen.0.24", "unseen.0.32")) \
                and not (OUT / "report_cpu_n16_24_32.md").exists():
            rc = subprocess.run([CPU_PY, str(Path(__file__).resolve()), "report-mixed", "cpu_n16_24_32"], cwd=REPO,
                                stdout=open(OUT / "cpu" / "report_cpu_n16_24_32.log", "a"), stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS="1")).returncode
            slack(f"REPORT n = 16・24・32 の暫定の表（乱数 0、CPU で生成した値を含む）-> outputs/cs_f1/report_cpu_n16_24_32.md rc={rc}")
        return True

    for set_name, seed, n in CPU_ORDER:
        nm = f"{set_name}.{seed}.{n}"
        s = SETS[set_name]
        out = OUT / "gen_cpu" / GEN_DIR[set_name] / f"s{seed}"
        tag = f"n{n}_s{seed}"
        if gpu_scored(set_name, seed, n) or (out / "scores" / f"{tag}_w5_perceptual.json").exists():
            event(f"CPU_CHAIN skip {nm} (already scored)")
            done_units.append(nm)
            continue
        if (OUT / "STOP_CPU").exists():
            event("CPU_CHAIN STOP_CPU file")
            break
        out.mkdir(parents=True, exist_ok=True)
        log = open(OUT / "cpu" / f"cpu.{nm}.log", "a")
        t0 = time.time()
        rc = subprocess.run([PY, str(REPO / "tools/cs_f1_cpu_gen.py"), "--threads", "4", "--model", SPEC["diffusion"],
                             "--refine", SPEC["refine"], "--cut_from", "0", "--list", str(s["list"]), "--data_root",
                             str(s["data"]), "--n", str(n), "--seeds", str(seed), "--batch", "24", "--out", str(out)],
                            cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            slack(f"CPU_CHAIN FAILED gen {nm} rc={rc} (outputs/cs_f1/cpu/cpu.{nm}.log)")
            return 1
        base.redraw(out, rows(s["list"]), tag)
        event(f"CPU_CHAIN generated {nm} ({time.time() - t0:.0f} s)")
        if not finish_scoring():
            return 1
        scoring = (nm, subprocess.Popen(["python3", str(REPO / "tools/seen_unseen_score_cpu.py"), "score", str(out),
                                         str(s["list"]), str(s["refs"]), "--tags", f"{tag}_w5", "--threads", "4"],
                                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT))
    if not finish_scoring():
        return 1
    rc = subprocess.run([CPU_PY, str(Path(__file__).resolve()), "report-mixed", "cpu_all"], cwd=REPO,
                        stdout=open(OUT / "cpu" / "report_cpu_all.log", "a"), stderr=subprocess.STDOUT,
                        env=dict(os.environ, OMP_NUM_THREADS="1")).returncode
    slack(f"CPU_CHAIN done; 全部の暫定の表（CPU で生成した値を含む）-> outputs/cs_f1/report_cpu_all.md rc={rc}")
    return 0


def gpu_scored(set_name, seed, n):
    seed, n = int(seed), int(n)
    return (OUT / "gen" / GEN_DIR[set_name] / f"s{seed}" / "scores" / f"n{n}_s{seed}_w5_perceptual.json").exists()


# ---------------------------------------------------------------- report (CPU)
def report(provisional=False, sets=("seen", "unseen"), cpu_unseen=False, mixed=None):
    sys.path.insert(0, str(REPO / "tools"))
    import csv
    import seen_unseen_report as rp

    if provisional:
        rp.NS = (16,)

    rp.MODELS = (*rp.MODELS, "F1cs")
    rp.NAMES["F1cs"] = "F1cs"
    rp.EXTRA_PAIRS = [("F1cs", "ii500"), ("F1", "F1cs")]
    old = list(csv.DictReader(open(BASE / "report_20261210_0900/per_image.csv", newline="")))
    for r in old:
        for k in rp.METRICS:
            r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
    def scored(r, s, seed, n):
        return (r / GEN_DIR[s] / f"s{seed}" / "scores" / f"n{n}_s{seed}_w5_perceptual.json").exists()

    cpu_units = []
    if mixed:   # every unit: the GPU generation if scored, else the CPU one (the user, 12/10 22:40)
        rp.NS = NS
        jobs_ = []
        for s in sets:
            for seed in SEEDS:
                for n in NS:
                    r = OUT / "gen" if scored(OUT / "gen", s, seed, n) else OUT / "gen_cpu"
                    if scored(r, s, seed, n):
                        jobs_.append((str(r / GEN_DIR[s] / f"s{seed}"), f"n{n}_s{seed}_w5",
                                      dict(method="F1cs", seed=seed, n=n), s, None))
                        if r.name == "gen_cpu":
                            cpu_units.append(f"{SETS_NAME[s]} 乱数 {seed} n = {n}")
    else:
        root = {s: OUT / ("gen_cpu" if cpu_unseen and s == "unseen" else "gen") for s in sets}
        jobs_ = [(str(root[s] / GEN_DIR[s] / f"s{seed}"), f"n{n}_s{seed}_w5", dict(method="F1cs", seed=seed, n=n), s, None)
                 for s in sets for seed in SEEDS for n in NS if scored(root[s], s, seed, n)]
    if provisional and not mixed:
        jobs_ = [j for j in jobs_ if j[2]["n"] == 16]
    new = rp.collect(jobs_, procs=4)
    csv_name = f"per_image_F1cs_{mixed}.csv" if mixed else (("per_image_F1cs_n16_cpu_unseen.csv" if cpu_unseen else "per_image_F1cs_n16.csv") if len(sets) == 2
                else "per_image_F1cs_n16_seen.csv") if provisional else "per_image_F1cs.csv"
    rp.write_csv(OUT / csv_name, new)
    rows_ = old + new
    methods = {s: ["V2", "CS", "public", "ii500", "iii500", "F1", "A", "C2", "F1cs"] for s in sets}
    total = {"seen": 600, "unseen": 800}
    head = ["# F1cs（ControlSketch 教師に F1 の精製の改良をかけた条件）の評価" + (
                "：暫定の表（CPU で生成した値を含む）" if mixed and cpu_units else "：n = 16 だけの暫定の表" if provisional else ""), "",
            f"`tools/cs_f1_cond.py report`（{time.strftime('%Y-%m-%d %H:%M')}）。F1cs の画像ごとの値：`outputs/cs_f1/" + csv_name + "`。"
            "ほかの手法は 12/10 09:00 の集計の値（`outputs/seen_unseen_large/report_20261210_0900/per_image.csv`、"
            "Unseen の V2・ControlSketch は締め切りまでに済んだ分）。採点の手順は同じ（`tools/swiftsketch_eval.py score`、"
            "R_out・R_elem・Top-1・Top-3 は `tools/seen_unseen_report.py` の関数）", "",
            "- F1cs：(ii) 500 の拡散モデル ＋ (ii) 500 の精製から F1 と同じ設定で 10K 追加学習した精製"
            "（`outputs/cs_f1/runs/F1cs`、引数の F1 との比較は `outputs/cs_f1/args_check.md`）",
            *([f"- **CPU で生成した F1cs の値（暫定）**：{'、'.join(cpu_units) if cpu_units else 'なし'}。ほかの F1cs の値は GPU で生成"
               "（`outputs/cs_f1/gen_cpu/`、`tools/cs_f1_cpu_gen.py`、nice 10・4 スレッド・batch 24。CPU は同じ乱数でも GPU と違う雑音を"
               "引く。本番は GPU の値で、GPU の生成が済んだ単位から GPU の値に置き換わる）"] if mixed else []),
            *(["- **Unseen の F1cs は CPU で生成した暫定の値**（"
                "`outputs/cs_f1/gen_cpu/unseen800/s0`、`tools/cs_f1_cpu_gen.py`、ユーザーの 12/10 夕方の依頼で GPU の空きを待たずに。CPU は同じ乱数でも GPU と違う雑音を引く。"
                "GPU の値が出たら `outputs/cs_f1/report_n16.md` が本番）"] if cpu_unseen else []),
            "- **F1cs の採点は CPU**（`tools/seen_unseen_score_cpu.py`、12/8 と同じ。手順・モデル・参照は同じで device = cpu）",
            "- 1 つ目の表の組：全手法（V2・ControlSketch を含む）がそろった画像。2 つ目の組：SwiftSketch 系だけがそろった画像"
            "（Unseen の n = 32 も 800 枚）", ""]
    lines1, _ = rp.tables(rows_, methods, total, "")
    sw_methods = {s: ["public", "ii500", "iii500", "F1", "A", "C2", "F1cs"] for s in sets}
    lines2, _ = rp.tables(rows_, sw_methods, total, "")
    lines2 = [x.replace("## Seen 600", "## SwiftSketch 系だけ：Seen 600").replace("## Unseen 800", "## SwiftSketch 系だけ：Unseen 800")
              for x in lines2]
    target = OUT / f"report_{mixed}.md" if mixed else OUT / ((("report_n16_cpu_unseen.md" if cpu_unseen else "report_n16.md") if len(sets) == 2
                     else "report_n16_seen.md") if provisional else "report.md")
    target.write_text("\n".join(head + ["# 全手法", ""] + lines1 + ["# SwiftSketch 系だけ", ""] + lines2) + "\n")
    print(target)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "worker":
        sys.exit(worker())
    elif cmd == "sched":
        OUT.mkdir(parents=True, exist_ok=True)
        sched()
    elif cmd == "jobs":
        print("\n".join(jobs()))
    elif cmd == "report":
        report()
    elif cmd == "train-cmd":
        print(" ".join(train_cmd(8)))
    elif cmd == "report-mixed":
        report(provisional=True, mixed=sys.argv[2])
    elif cmd == "cpu-chain":
        sys.exit(cpu_chain())
    elif cmd == "provisional-cpu":
        report(provisional=True, cpu_unseen=True)
    elif cmd == "fallback":
        sys.exit(fallback(now_=sys.argv[2:3] == ["now"]))
    elif cmd == "provisional":
        report(provisional=True, sets=tuple(sys.argv[2:]) or ("seen", "unseen"))
    else:
        raise SystemExit(__doc__)
