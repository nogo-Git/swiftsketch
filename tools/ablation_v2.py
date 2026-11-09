"""Ablations of V2 for the workshop slides: the initialization alone and the loss terms.

V2 = outputs/main_v2/runs/V2_n16_s0 (run_main_v2_dist.sh: object_sketching_table_v2.py
--zero_order interior, configs/element_weights_v2 with its mask_verification.json,
w_k = 1/K, mode d0b, beta 0.5, n = 16, seed 0). Every run here is that command
(printed by tools/ablation_v2_show.sh from run_one of run_v2_chain.sh at HEAD) with the
output paths moved to outputs/ablation_v2 and only the arguments below appended,
in the way the workshop-draft runs cut the same terms:

    exp1  InitOnlyV2_n16_s0  --geo_pos_weight 0 --geo_cov_weight 0 --geo_tan_weight 0
                             (C3 of run_review_dist.sh, outputs/review_c2c3)
    exp2  NoSDSV2_n16_s0     --sds_loss_weight 0    (mode nosds of run_v2_chain.sh)
          PosOnlyV2_n16_s0   --geo_cov_weight 0     (mode posonly)
          CovOnlyV2_n16_s0   --geo_pos_weight 0     (mode covonly)

The code is a frozen copy of git HEAD (ControlSketch, losses, configs; nothing in the
files V2 reads has been committed since main_v2's 1bdacf8ed16) in OUT/code, and the
semantic cache a copy of outputs/main_v2/runs/_semantic_cache, so the SAM3 masks and
the initial strokes are those of main_v2. exp2 starts only after the 50 exp1 runs.

    OUT/runs/<tag>/<class>/<sample>/<sample>_16_strokes_<tag>/
    OUT/claims/<tag>__<sample>/{info.json, done.json}   host, GPU, seconds, sharing
    OUT/attempts/<tag>__<sample>.json                   failures (at most 2 attempts)
    OUT/claims/eval__<tag>/                             evaluation (tools/ablation_v2_eval.sh)

GPUs: OUT/pool.txt (the 16 GPUs that passed the one-image check, less the two Ada
GPUs kept for the timing runs). The scheduler (one process, npalgpu01) scans the pool
every SCAN s, releases claims whose worker is gone, and starts a worker on a pool GPU
that was idle on two scans in a row when fewer than MAX_WORKERS workers of this
experiment run and the teacher expansion (outputs/teacher_v2/expand_500) is not
short of its own GPUs (it is never touched, only its status.json is read). A worker
looks at its GPU every SCAN s during a sketch; any other process (another user or one
of my other jobs) makes it finish the sketch in progress and exit. OUT/STOP stops
the scheduler and every worker after its current sketch.

Usage:
    python tools/ablation_v2.py prepare          (code copy, cache copy, args.md)
    setsid nohup python -u tools/ablation_v2.py scheduler >> OUT/scheduler.log 2>&1 < /dev/null &
    python tools/ablation_v2.py worker UUID      (started by the scheduler)
"""

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/ablation_v2"
MAIN = REPO / "outputs/main_v2"
CODE = OUT / "code"
SHOW = OUT / ".show"          # scratch OUT_BASE of ablation_v2_show.sh (empty class dirs only)
EXPAND = REPO / "outputs/teacher_v2/expand_500"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
N = 16
CONDITIONS = {
    "InitOnlyV2_n16_s0": (1, ["--geo_pos_weight", "0", "--geo_cov_weight", "0", "--geo_tan_weight", "0"]),
    "NoSDSV2_n16_s0": (2, ["--sds_loss_weight", "0"]),
    "PosOnlyV2_n16_s0": (2, ["--geo_cov_weight", "0"]),
    "CovOnlyV2_n16_s0": (2, ["--geo_pos_weight", "0"]),
}
MAX_WORKERS = 10
SCAN = 300
LOOK = 60
EVAL_MIN_MIB = 20000          # the 7B recognition model does not fit an A4000
USER = os.environ.get("USER", "takei")


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def save_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def pool():
    return [tuple(line.split()[:2]) for line in (OUT / "pool.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def images():
    """(class, npz) of main_v2 V2_n16_s0, in its order (house first)."""
    rows = []
    for line in (MAIN / "dist/jobs.txt").read_text().splitlines():
        root, tag, n, seed, beta, mode, cls, target = line.split("|")
        if tag == "V2_n16_s0":
            rows.append((cls, Path(target)))
    assert len(rows) == 50, len(rows)
    return rows


def v2_command(cls, target):
    """The main_v2 V2 command line of this image (as run, with paths in outputs/main_v2)."""
    SHOW.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([str(REPO / "tools/ablation_v2_show.sh"), cls, str(target)], text=True,
                         capture_output=True, env=dict(os.environ, SHOW_BASE=str(SHOW)), check=True)
    lines = [x for x in out.stdout.splitlines() if x.strip()]
    assert len(lines) == 1, out.stdout + out.stderr
    return [t.replace(str(SHOW), str(MAIN)) for t in shlex.split(lines[0])]


def command(tag, cls, target):
    """(argv, run dir): the V2 command with OUT paths and the condition's arguments appended."""
    base = v2_command(cls, target)
    cmd = [t.replace(str(MAIN / "runs/V2_n16_s0"), str(OUT / "runs" / tag))
            .replace(str(MAIN / "runs/_semantic_cache"), str(OUT / "runs/_semantic_cache"))
            .replace("_strokes_V2_n16_s0", f"_strokes_{tag}") for t in base]
    cmd += CONDITIONS[tag][1]
    run_name = f"{target.stem}_{N}_strokes_{tag}"
    return cmd, OUT / "runs" / tag / cls / target.stem / run_name


def args_diff(tag, cls, target):
    """Tokens of the condition's command that differ from V2's once the output paths are mapped back."""
    base = v2_command(cls, target)
    cmd, _ = command(tag, cls, target)
    back = [t.replace(str(OUT / "runs" / tag), str(MAIN / "runs/V2_n16_s0"))
             .replace(str(OUT / "runs/_semantic_cache"), str(MAIN / "runs/_semantic_cache"))
             .replace(f"_strokes_{tag}", "_strokes_V2_n16_s0") for t in cmd]
    return back[:len(base)] == base, back[len(base):]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if not CODE.exists():
        CODE.mkdir()
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        archive = OUT / "code.tar"
        subprocess.run(["git", "-C", str(REPO), "archive", "-o", str(archive), head,
                        "ControlSketch", "losses", "configs"], check=True)
        with tarfile.open(archive) as t:
            t.extractall(CODE)
        archive.unlink()
        (CODE / "HEAD").write_text(head + "\n")
    cache = OUT / "runs/_semantic_cache"
    if not cache.exists():
        shutil.copytree(MAIN / "runs/_semantic_cache", cache)
    lines = ["# 各条件の実行引数（V2 との差）", ""]
    cls, target = images()[0]
    v2 = v2_command(cls, target)
    lines += [f"V2（main_v2、{cls}/{target.stem}、cwd = ControlSketch）：", "", "```", shlex.join(v2), "```", ""]
    for tag, (exp, extra) in CONDITIONS.items():
        same = [args_diff(tag, c, t) for c, t in images()]
        ok = all(s for s, _ in same) and all(e == extra for _, e in same)
        cmd, run_dir = command(tag, cls, target)
        lines += [f"## 実験 {exp}：{tag}", "",
                  f"V2 との差（出力先の {MAIN}/runs → {OUT}/runs と run 名の置き換えを戻した後）："
                  f"末尾の `{' '.join(extra)}` のみ — 50 枚すべてで {'確認済み' if ok else '不一致あり'}",
                  "", "```", shlex.join(cmd), "```", ""]
        if not ok:
            raise SystemExit(f"{tag}: arguments differ from V2 beyond {extra}")
    lines += [f"コード：{CODE}（git HEAD {(CODE / 'HEAD').read_text().strip()} の ControlSketch・losses・configs）。"
              "cwd はその ControlSketch。v2 のラッパーが既定で足す --element_weight_root と "
              "mask_verification.json はコピーの configs/element_weights_v2 を指す（2 反復の試し実行で config.npy を V2 と比べ、違いはこの 2 つのパス・出力先・キャッシュ・切った重みだけ）。"]
    (OUT / "args.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- GPUs

def ssh(host, cmd, timeout=60):
    if host == socket.gethostname():
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["timeout", str(timeout - 5), "ssh", "-n", "-o", "BatchMode=yes", "-o",
                           "ConnectTimeout=10", host, cmd], capture_output=True, text=True, timeout=timeout)


SCAN_CMD = ("nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader,nounits; echo ===; "
            "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read u p; do "
            "echo \"$u $p $(ps -o user= -p $p)\"; done; echo ===; "
            "ps -u $USER -o pid=,args= | grep -F 'tools/ablation_v2.py worker' | grep -v grep")


def scan(host):
    """{'gpus': {uuid: (used, total)}, 'apps': [(uuid, pid, user)], 'workers': {uuid: pid}}."""
    out = ssh(host, SCAN_CMD)
    if out.returncode not in (0, 1) or "===" not in out.stdout:
        raise RuntimeError(f"scan {host}: {out.stderr.strip()}")
    gpus_txt, apps_txt, procs_txt = (out.stdout.split("===\n") + ["", ""])[:3]
    gpus = {}
    for line in gpus_txt.splitlines():
        u, used, total = [x.strip() for x in line.split(",")]
        gpus[u] = (int(used), int(total))
    apps = [tuple(line.split()[:3]) for line in apps_txt.splitlines() if len(line.split()) >= 2]
    workers = {}
    for line in procs_txt.splitlines():
        parts = line.split()
        # the python worker itself, not a shell whose command line contains it
        if (len(parts) >= 5 and parts[1].endswith("/python") and parts[2] == "-u"
                and parts[3] == "tools/ablation_v2.py" and parts[4] == "worker"):
            workers[parts[parts.index("worker") + 1]] = int(parts[0])
    return {"gpus": gpus, "apps": apps, "workers": workers}


def descends(pid, root):
    while pid > 1:
        if pid == root:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


def local_free(uuid):
    s = scan(socket.gethostname())
    used = s["gpus"][uuid][0]
    return used < 1024 and not [a for a in s["apps"] if a[0] == uuid]


# ----------------------------------------------------------------------------- jobs

def done(key):
    return (OUT / "claims" / key / "done.json").exists()


def attempts(key):
    path = OUT / "attempts" / f"{key}.json"
    return json.loads(path.read_text()) if path.exists() else []


def gen_keys(exp):
    return [(f"{tag}__{t.stem}", tag, c, t) for tag, (e, _) in CONDITIONS.items() if e == exp
            for c, t in images()]


def todo(big_gpu):
    """Claimable jobs in order: exp1 runs, eval of exp1, exp2 runs, evals of exp2."""
    rows = []
    exp1 = gen_keys(1)
    exp1_done = all(done(k) for k, *_ in exp1)
    rows += [("gen", *r) for r in exp1]
    if exp1_done:
        rows.append(("eval", "eval__InitOnlyV2_n16_s0", "InitOnlyV2_n16_s0", None, None))
        exp2 = gen_keys(2)
        rows += [("gen", *r) for r in exp2]
        for tag, (e, _) in CONDITIONS.items():
            if e == 2 and all(done(k) for k, t, *_ in exp2 if t == tag):
                rows.append(("eval", f"eval__{tag}", tag, None, None))
    out = []
    for kind, key, tag, cls, target in rows:
        if (OUT / "claims" / key).exists() or len(attempts(key)) >= 2:
            continue
        if kind == "eval" and not big_gpu:
            continue
        out.append((kind, key, tag, cls, target))
    return out


def run_watched(uuid, cmd, cwd, log_path, env):
    """Run cmd; look at the GPU every SCAN s for processes that are not ours."""
    state = {"foreign": set(), "shared": set(), "stop": False}
    start = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as out:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)

        def watch():
            while not state["stop"]:
                try:
                    for u, p, *who in scan(socket.gethostname())["apps"]:
                        if u == uuid and not descends(int(p), proc.pid):
                            user = who[0] if who else "?"
                            state["shared"].add(f"{p}:{user}")
                            if user != USER:
                                state["foreign"].add(f"{p}:{user}")
                except Exception as error:  # noqa: BLE001
                    log(f"scan failed: {error}")
                for _ in range(SCAN):
                    if state["stop"]:
                        return
                    time.sleep(1)

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        code = proc.wait()
        state["stop"] = True
    return code, round(time.time() - start, 1), state


def iter0_check(tag, cls, target, run_dir):
    """Is svg_iter0.svg the same file as main_v2 V2's (exp1)?"""
    mine = run_dir / "svg_logs/svg_iter0.svg"
    ref = MAIN / f"runs/V2_n16_s0/{cls}/{target.stem}/{target.stem}_16_strokes_V2_n16_s0/svg_logs/svg_iter0.svg"
    if not mine.exists() or not ref.exists():
        return None
    return mine.read_bytes() == ref.read_bytes()


def worker(uuid):
    host = socket.gethostname()
    total = scan(host)["gpus"][uuid][1]
    model = subprocess.check_output(["nvidia-smi", f"--id={uuid}", "--query-gpu=name",
                                     "--format=csv,noheader"], text=True).strip()
    log(f"WORKER host={host} gpu={uuid} model={model} pid={os.getpid()}")
    for d in ("claims", "attempts", "logs"):
        (OUT / d).mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PATH=str(Path(PY).parent) + ":" + os.environ["PATH"])
    failures = 0
    while True:
        if (OUT / "STOP").exists():
            log("STOP file")
            break
        jobs = todo(total >= EVAL_MIN_MIB)
        if not jobs:
            log("NO_JOBS_LEFT")
            break
        try:
            free = local_free(uuid)
            if free:
                time.sleep(LOOK)
                free = local_free(uuid)
        except Exception as error:  # noqa: BLE001
            log(f"scan failed before a claim: {error}; exiting")
            break
        if not free:
            log("VACATED: GPU not free before a claim")
            break
        job = None
        for row in todo(total >= EVAL_MIN_MIB):
            try:
                (OUT / "claims" / row[1]).mkdir()
                job = row
                break
            except FileExistsError:
                continue
        if job is None:
            continue
        kind, key, tag, cls, target = job
        claim = OUT / "claims" / key
        info = {"host": host, "gpu": uuid, "model": model, "pid": os.getpid(), "kind": kind, "tag": tag,
                "class": cls, "sample": target.stem if target else None,
                "start": datetime.now().isoformat(timespec="seconds")}
        save_json(claim / "info.json", info)
        log(f"CLAIM {key}")
        if kind == "gen":
            cmd, run_dir = command(tag, cls, target)
            info["command"] = cmd
            save_json(claim / "info.json", info)
            code, seconds, state = run_watched(uuid, cmd, CODE / "ControlSketch",
                                               OUT / "logs" / f"{key}.log", env)
            pngs = run_dir / "svg_to_png"
            loop = None
            if (pngs / "iter_2000.png").exists() and (pngs / "iter_0000.png").exists():
                loop = round((pngs / "iter_2000.png").stat().st_mtime - (pngs / "iter_0000.png").stat().st_mtime, 1)
            ok = code == 0 and (run_dir / "final_svg.svg").is_file()
            extra = {"loop_seconds": loop, "iter0_same_as_v2": iter0_check(tag, cls, target, run_dir)}
        else:
            cmd = [str(REPO / "tools/ablation_v2_eval.sh"), tag, uuid]
            code, seconds, state = run_watched(uuid, cmd, REPO, OUT / "logs" / f"{key}.log", env)
            ok = code == 0
            extra = {}
        result = {"returncode": code, "seconds": seconds, **extra,
                  "shared_with": sorted(state["shared"]), "other_users": sorted(state["foreign"]),
                  "end": datetime.now().isoformat(timespec="seconds")}
        if ok:
            save_json(claim / "done.json", {**info, **result})
            log(f"DONE {key} {seconds} s shared={result['shared_with']} {extra}")
            failures = 0
        else:
            save_json(OUT / "attempts" / f"{key}.json", attempts(key) + [{**info, **result}])
            os.replace(claim, OUT / "attempts" / f"{key}.claim.{int(time.time())}")
            log(f"FAILED {key} rc={code}")
            failures += 1
            if failures >= 2:
                log("TWO_FAILURES_IN_A_ROW")
                break
        if result["shared_with"]:
            log(f"VACATED: another process on the GPU {result['shared_with']}; the job in progress was finished")
            break
    log("WORKER_END")


# ----------------------------------------------------------------------------- scheduler

def expansion_needs_gpus():
    """True while the teacher expansion has pending images and fewer workers than its maximum."""
    try:
        s = json.loads((EXPAND / "scheduler/status.json").read_text())
    except (OSError, ValueError):
        return True
    if time.time() - s.get("updated_unix", 0) > 900:
        return False  # its scheduler is not running
    return (not s.get("stopped") and s.get("eligible_pending_images", 0) > 0
            and len(s.get("active_workers", [])) < s.get("max_gpus", 8))


def expansion_pool():
    s = json.loads((EXPAND / "scheduler/settings_20261109.json").read_text())
    return {line.split()[1] for line in Path(s["pool"]).read_text().splitlines() if line.strip()}


def flag_progress(events):
    """EXP1_DONE / EXP2_DONE when the generation and the evaluation of an experiment are done."""
    for exp in (1, 2):
        flag = OUT / f"EXP{exp}_DONE"
        tags = [t for t, (e, _) in CONDITIONS.items() if e == exp]
        if not flag.exists() and all(done(k) for k, *_ in gen_keys(exp)) \
                and all(done(f"eval__{t}") for t in tags):
            flag.write_text(datetime.now().isoformat(timespec="seconds") + "\n")
            events.append(f"EXP{exp}_DONE")


def scheduler():
    my_pool = pool()
    hosts = sorted({h for h, _ in my_pool})
    idle_streak = {}
    (OUT / "workers").mkdir(exist_ok=True)
    (OUT / "stale").mkdir(exist_ok=True)
    (OUT / "scheduler.pid").write_text(f"{os.getpid()} {socket.gethostname()}\n")
    log(f"SCHEDULER pid={os.getpid()} pool={len(my_pool)} max_workers={MAX_WORKERS} scan={SCAN}s")
    while True:
        stop = (OUT / "STOP").exists()
        with ThreadPoolExecutor(max_workers=len(hosts)) as ex:
            futures = {h: ex.submit(scan, h) for h in hosts}
        scans = {}
        for h, f in futures.items():
            try:
                scans[h] = f.result()
            except Exception as error:  # noqa: BLE001
                log(f"SCAN_FAILED {h}: {error}")
        mine = {(h, u): pid for h, s in scans.items() for u, pid in s["workers"].items()}
        # release claims whose worker is gone (no done.json, worker pid not running on its host)
        for claim in (OUT / "claims").glob("*") if (OUT / "claims").exists() else []:
            if (claim / "done.json").exists() or not (claim / "info.json").exists():
                continue
            info = json.loads((claim / "info.json").read_text())
            if info["host"] in scans and mine.get((info["host"], info["gpu"])) != info["pid"]:
                os.replace(claim, OUT / "stale" / f"{claim.name}.{int(time.time())}")
                log(f"STALE {claim.name} (worker {info['host']} {info['pid']} gone)")
        events = []
        flag_progress(events)
        for e in events:
            log(e)
        remaining = todo(True)
        if not remaining and not mine:
            log("ALL_DONE")
            break
        if stop and not mine:
            log("STOP file, no worker left")
            break
        try:
            need, exp_pool = expansion_needs_gpus(), expansion_pool()
        except Exception as error:  # noqa: BLE001
            need, exp_pool = True, set()
            log(f"expansion status unreadable: {error}")
        started = 0
        for host, uuid in my_pool:
            s = scans.get(host)
            if s is None or uuid not in s["gpus"]:
                idle_streak[uuid] = 0
                continue
            idle = s["gpus"][uuid][0] < 1024 and not [a for a in s["apps"] if a[0] == uuid]
            idle_streak[uuid] = idle_streak.get(uuid, 0) + 1 if idle else 0
            if (stop or not remaining or idle_streak[uuid] < 2 or (host, uuid) in mine
                    or len(mine) + started >= MAX_WORKERS or len(scans) != len(hosts)):
                continue
            if need and uuid in exp_pool:
                continue  # leave it to the teacher expansion, short of GPUs
            if all(r[0] == "eval" for r in remaining) and s["gpus"][uuid][1] < EVAL_MIN_MIB:
                continue
            logf = OUT / "workers" / f"{host}_{uuid}.log"
            cmd = (f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {PY} -u tools/ablation_v2.py "
                   f"worker {uuid} >> {logf} 2>&1 < /dev/null & echo $!")
            out = ssh(host, cmd)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                (OUT / "workers" / f"{host}_{uuid}.pid").write_text(out.stdout.strip() + "\n")
                log(f"WORKER_START {host} {uuid} pid={out.stdout.strip()}")
                started += 1
                idle_streak[uuid] = 0
            else:
                log(f"LAUNCH_FAILED {host} {uuid}: {out.stderr.strip()}")
        n_done = sum(done(k) for e in (1, 2) for k, *_ in gen_keys(e))
        log(f"STATUS gen_done={n_done}/200 workers={len(mine) + started} remaining_claimable={len(remaining)} "
            f"expansion_needs_gpus={need}")
        time.sleep(SCAN)
    log("SCHEDULER_END")


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "prepare":
        prepare()
    elif action == "worker":
        worker(sys.argv[2])
    elif action == "scheduler":
        scheduler()
    elif action == "show":
        tag, sample = sys.argv[2], sys.argv[3]
        cls, target = next((c, t) for c, t in images() if t.stem == sample)
        print(shlex.join(command(tag, cls, target)[0]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
