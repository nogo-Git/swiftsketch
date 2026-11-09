"""Effect of the adaptive position-loss sampling (--geo_pos_max_segment_length 4) on V2.

V2 of the main table (outputs/main_v2, run_main_v2_dist.sh): object_sketching_table_v2.py
--zero_order interior, the v2 tables, w_k = 1/K, mode d0b, beta 0.5. Here the same
50 evaluation images, n = 16, seed 0, with the frozen code of the teacher expansion
(outputs/teacher_v2/expand_500/code: the main_v2 code plus the adaptive sampling,
whose default 0 keeps the old sampling) and --geo_pos_max_segment_length 4.
The arguments are run_one_args of that code (the run_one of run_v2_chain.sh); the
semantic cache is a copy of outputs/main_v2/runs/_semantic_cache, so SAM3 masks and
the initial strokes are those of main_v2 V2_n16_s0. Nothing outside OUT is written.

    OUT/runs/A4V2_n16_s0/<class>/<sample>/<sample>_16_strokes_A4V2_n16_s0/
    OUT/claims/<sample>/{info.json, done.json}   host, GPU, seconds, loop seconds,
                                                  whether another process shared the GPU
    OUT/attempts/<sample>.json                    failures (at most 2 attempts)

Worker (one per GPU UUID, on that GPU's host): before every image the GPU must hold
no compute process and < 1 GiB on two looks LOOK s apart, and my GPUs in use (the
expansion's active workers plus any other GPU with a compute process of mine,
this one excluded) must be fewer than MAX_MY_GPUS. During a run the GPU is looked
at every SCAN s; another user's process makes the worker finish this sketch and exit.
OUT/STOP stops a worker after its current sketch.

Usage:
    python tools/adaptive4_check.py prepare
    CUDA_VISIBLE_DEVICES=UUID setsid nohup python tools/adaptive4_check.py worker UUID \
        >> OUT/worker_<host>_<uuid8>.log 2>&1 < /dev/null &
    python tools/adaptive4_check.py summary      (after tools/adaptive4_check_eval.sh)
"""

import csv
import json
import os
import shutil
import socket
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/adaptive4_check"
MAIN = REPO / "outputs/main_v2"
EXPAND = REPO / "outputs/teacher_v2/expand_500"
CODE = EXPAND / "code"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
TAG = "A4V2_n16_s0"
N = 16
HOSTS = ("npalgpu01", "npalgpu02", "npalgpu03", "npalgpu07", "npalgpu08", "npalgpu09")
MAX_MY_GPUS = 10
LOOK = 60
SCAN = 60
USER = os.environ.get("USER", "takei")


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def jobs():
    """(class, npz path) of main_v2 V2_n16_s0, in its order (house first)."""
    rows = []
    for line in (MAIN / "dist/jobs.txt").read_text().splitlines():
        root, tag, n, seed, beta, mode, cls, target = line.split("|")
        if tag == "V2_n16_s0":
            rows.append((cls, Path(target)))
    assert len(rows) == 50, len(rows)
    return rows


def command(cls, target):
    sys.path.insert(0, str(CODE / "tools"))
    from table_uniform_init_check import run_one_args

    run_name = f"{target.stem}_{N}_strokes_{TAG}"
    out_dir = OUT / "runs" / TAG / cls
    args = run_one_args(target, cls, N, out_dir, run_name, OUT / "runs/_semantic_cache")
    args += ["--geo_pos_max_segment_length", "4", "--use_wandb", "0"]
    cmd = [PY, str(CODE / "ControlSketch/object_sketching_table_v2.py"), "--zero_order", "interior"] + args
    return cmd, out_dir / target.stem / run_name


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "runs/_semantic_cache"
    if not cache.exists():
        shutil.copytree(MAIN / "runs/_semantic_cache", cache)
    generation = json.loads((EXPAND / "generation.json").read_text())
    cls, target = jobs()[0]
    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "code": str(CODE),
        "code_head": generation["head"],
        "code_sha256": {k: generation["source_sha256"][k] for k in
                        ("ControlSketch/config.py", "ControlSketch/object_sketching.py",
                         "losses/geo_loss.py", "ControlSketch/object_sketching_table_v2.py",
                         "tools/table_uniform_init_check.py")},
        "baseline": str(MAIN / "runs/V2_n16_s0"),
        "semantic_cache": f"copy of {MAIN / 'runs/_semantic_cache'}",
        "example_command": command(cls, target)[0],
        "images": [f"{c} {t.stem}" for c, t in jobs()],
    }
    path = OUT / "generation.json"
    if not path.exists():
        save_json(path, info)
    print(f"prepared {OUT}")


def gpu_apps(host=None):
    """[(uuid, pid)] of compute processes, locally or on host."""
    q = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]
    if host:
        q = ["timeout", "30", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, " ".join(q)]
    out = subprocess.run(q, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed on {host or 'local'}: {out.stderr.strip()}")
    return [tuple(x.strip() for x in line.split(",")) for line in out.stdout.splitlines() if line.strip()]


def gpu_used_mib(uuid):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used",
                                   "--format=csv,noheader,nounits"], text=True, timeout=60)
    for line in out.splitlines():
        u, used = [x.strip() for x in line.split(",")]
        if u == uuid:
            return int(used)
    raise RuntimeError(f"{uuid} not on this host")


def owner(pid):
    out = subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True)
    return out.stdout.strip() or "?"


def gpu_free(uuid):
    return gpu_used_mib(uuid) < 1024 and not [p for u, p in gpu_apps() if u == uuid]


def my_other_gpus(uuid):
    """GPUs in use by me apart from this one: the expansion's active workers and any GPU
    with a compute process of mine (an unreachable host counts as unknown -> raise)."""
    status = json.loads((EXPAND / "scheduler/status.json").read_text())
    used = {u for h, u in status["active_workers"]}
    for host in HOSTS:
        q = ("for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
             "u=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | "
             "awk -F', ' -v p=$p '$1==p{print $2}'); echo \"$u $(ps -o user= -p $p)\"; done")
        out = subprocess.run(["timeout", "40", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                              host, q], capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise RuntimeError(f"cannot scan {host}")
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == USER:
                used.add(parts[0])
    used.discard(uuid)
    return used


def descends(pid, root):
    while pid > 1:
        if pid == root:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


def wait_ready(uuid):
    """True when the GPU was free on two looks and the GPU budget allows one more."""
    while True:
        if (OUT / "STOP").exists():
            return False
        try:
            if gpu_free(uuid):
                time.sleep(LOOK)
                if gpu_free(uuid):
                    others = my_other_gpus(uuid)
                    if len(others) < MAX_MY_GPUS:
                        return True
                    log(f"WAIT budget: {len(others)} other GPUs of mine in use")
                else:
                    log("WAIT GPU taken during the second look")
                    return None
            else:
                users = sorted({owner(p) for u, p in gpu_apps() if u == uuid})
                log(f"GPU not free (users {users})")
                return None
        except Exception as error:  # noqa: BLE001 - a failed scan means "unknown": do not start
            log(f"WAIT scan failed: {error}")
        time.sleep(300)


def run_one(uuid, cls, target, claim):
    cmd, run_dir = command(cls, target)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PATH=str(Path(PY).parent) + ":" + os.environ["PATH"])
    log_path = OUT / "logs" / f"{target.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"foreign": set(), "shared": set(), "stop": False}
    start = time.time()
    with log_path.open("a") as out:
        proc = subprocess.Popen(cmd, cwd=CODE / "ControlSketch", env=env, stdout=out, stderr=subprocess.STDOUT)

        def watch():
            while not state["stop"]:
                try:
                    for u, p in gpu_apps():
                        if u == uuid and not descends(int(p), proc.pid):
                            who = owner(p)
                            state["shared"].add(f"{p}:{who}")
                            if who != USER:
                                state["foreign"].add(f"{p}:{who}")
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
    seconds = round(time.time() - start, 1)
    pngs = run_dir / "svg_to_png"
    loop = None
    if (pngs / "iter_2000.png").exists() and (pngs / "iter_0000.png").exists():
        loop = round((pngs / "iter_2000.png").stat().st_mtime - (pngs / "iter_0000.png").stat().st_mtime, 1)
    ok = code == 0 and (run_dir / "final_svg.svg").is_file()
    return ok, {"returncode": code, "seconds": seconds, "loop_seconds": loop,
                "shared_with": sorted(state["shared"]), "other_users": sorted(state["foreign"]),
                "end": datetime.now().isoformat(timespec="seconds")}


def worker(uuid):
    host = socket.gethostname()
    model = subprocess.check_output(["nvidia-smi", f"--id={uuid}", "--query-gpu=name",
                                     "--format=csv,noheader"], text=True).strip()
    log(f"WORKER host={host} gpu={uuid} model={model} pid={os.getpid()}")
    (OUT / "claims").mkdir(exist_ok=True)
    (OUT / "attempts").mkdir(exist_ok=True)
    failures = 0
    while True:
        todo = []
        for cls, target in jobs():
            claim = OUT / "claims" / target.stem
            attempts = OUT / "attempts" / f"{target.stem}.json"
            n_failed = len(json.loads(attempts.read_text())) if attempts.exists() else 0
            if not claim.exists() and n_failed < 2:
                todo.append((cls, target))
        if not todo:
            log("NO_JOBS_LEFT")
            break
        ready = wait_ready(uuid)
        if ready is None:
            log("VACATED: GPU not free")
            break
        if not ready:
            log("STOP file")
            break
        for cls, target in todo:
            claim = OUT / "claims" / target.stem
            try:
                claim.mkdir()
                break
            except FileExistsError:
                continue
        else:
            continue
        info = {"host": host, "gpu": uuid, "model": model, "pid": os.getpid(), "class": cls,
                "sample": target.stem, "start": datetime.now().isoformat(timespec="seconds")}
        save_json(claim / "info.json", info)
        log(f"CLAIM {cls}/{target.stem}")
        ok, result = run_one(uuid, cls, target, claim)
        if ok:
            save_json(claim / "done.json", {**info, **result})
            log(f"DONE {target.stem} {result['seconds']} s loop {result['loop_seconds']} s "
                f"shared={result['shared_with']}")
            failures = 0
        else:
            attempts = OUT / "attempts" / f"{target.stem}.json"
            previous = json.loads(attempts.read_text()) if attempts.exists() else []
            save_json(attempts, previous + [{**info, **result}])
            shutil.rmtree(claim)
            log(f"FAILED {target.stem} rc={result['returncode']}")
            failures += 1
            if failures >= 2:
                log("TWO_FAILURES_IN_A_ROW")
                break
        if result["other_users"]:
            log(f"VACATED: other user on the GPU {result['other_users']}; sketch finished")
            break
        if (OUT / "STOP").exists():
            log("STOP file")
            break
    log("WORKER_END")


# ----------------------------------------------------------------------------- summary

def summary():
    sys.path.insert(0, str(REPO / "tools"))
    import summarize_main_v2 as smv
    import check_main_v2 as cmv

    A = OUT / "analysis"
    base_sources = smv.sources

    def sources(method, n, seed):
        if method == "A4V2":
            return (A / f"{TAG}_eval/{TAG}_scores.csv", A / f"{TAG}_edge_prf.csv",
                    A / f"perceptual/{TAG}.json", A / f"{TAG}_eval_inputs/{TAG}.csv", TAG)
        return base_sources(method, n, seed)

    smv.sources = sources
    cmv.sources = sources
    reference = smv.Reference()  # outline / element contours of main_v2 V2_n16_s0 (unchanged)
    a4 = smv.load("A4V2", 16, 0, reference)
    v2 = smv.load("V2", 16, 0, reference)
    out = OUT / "summary"
    out.mkdir(exist_ok=True)

    rows, lines = [], []
    for m in smv.METRICS:
        d, se, p, k = smv.paired([a4], [v2], m)
        rows.append({"metric": m, "A4V2": smv.image_mean(a4, m), "V2": smv.image_mean(v2, m),
                     "diff": d, "se": se, "wilcoxon_p": p, "images": k})
        f = smv.digits(m)
        lines.append(f"| {m} | {smv.half_up(smv.image_mean(v2, m), f)} | {smv.half_up(smv.image_mean(a4, m), f)} "
                     f"| {d:+.{f}f} ± {se:.{f}f} | {p:.2g} | {k} |")
    with (out / "comparison.csv").open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "per_image.csv").open("w", newline="") as s:
        w = csv.writer(s)
        w.writerow(["image", "class", *[f"{m}_{x}" for m in smv.METRICS for x in ("V2", "A4V2")]])
        for k in sorted(a4):
            w.writerow([k, a4[k]["class"], *[a4_v for m in smv.METRICS for a4_v in (v2[k][m], a4[k][m])]])

    # lines along the image border, house_7 / 15 / 27 (check_main_v2.house_border's rule)
    import numpy as np
    from PIL import Image, ImageDraw
    border_lines, sheet_rows = [], []
    for sample in cmv.HOUSES:
        fg = np.load(cmv.SAMPLES / "house" / f"{sample}.npz", allow_pickle=True)["mask"] > 0
        h, w_ = fg.shape
        cells, images = [], []
        for method in ("V2", "A4V2"):
            png = cmv.sketches(method, 16, 0)[sample][1]
            images.append(png)
            border = []
            for p in cmv.paths_of(png.parent / "final_svg.svg"):
                pts = cmv.sample_cubic(p)
                near = {"top": pts[:, 1] <= cmv.BORDER, "bottom": pts[:, 1] >= h - cmv.BORDER,
                        "left": pts[:, 0] <= cmv.BORDER, "right": pts[:, 0] >= w_ - cmv.BORDER}
                border += [e for e, mask in near.items() if mask.mean() >= cmv.BORDER_SHARE]
            cells.append(f"{len(border)}" + (f"（{'・'.join(sorted(set(border)))}）" if border else ""))
        border_lines.append(f"| {sample} | {cells[0]} | {cells[1]} | bottom {int(fg[-1].sum())} |")
        sheet_rows.append((sample, [images[0].parent / "input.png", *images]))
    size = 256
    sheet = Image.new("RGB", (size * 3, (size + 16) * 3 + 16), "white")
    draw = ImageDraw.Draw(sheet)
    for j, label in enumerate(("input", "V2 (main_v2)", "V2 + adaptive4")):
        draw.text((j * size + 4, 2), label, fill=(0, 0, 0))
    for i, (sample, paths) in enumerate(sheet_rows):
        y = 16 + i * (size + 16)
        draw.text((4, y + 2), sample, fill=(200, 0, 0))
        for j, p in enumerate(paths):
            im = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
            sheet.paste(im, (j * size, y + 16))
    sheet.save(out / "house_border.png")

    # time: this check (claims/done.json) and main_v2 V2_n16_s0 (dist/claims), by GPU model
    mine = {}
    for path in (OUT / "claims").glob("*/done.json"):
        d = json.loads(path.read_text())
        mine[d["sample"]] = d
    base = {}
    for info in (MAIN / "dist/claims").glob("V2_n16_s0__*/info"):
        kv = dict(line.split("=", 1) for line in info.read_text().splitlines())
        kv.update(dict(line.split("=", 1) for line in (info.parent / "done").read_text().splitlines()))
        base[info.parent.name.split("__", 1)[1]] = kv
    time_lines = []
    models = sorted({d["model"] for d in mine.values()})
    for model in models:
        a = [d["seconds"] for d in mine.values() if d["model"] == model and not d["shared_with"]]
        b = [float(base[s]["seconds"]) for s in base if base[s]["model"] == model]
        same = [s for s, d in mine.items() if d["model"] == model and not d["shared_with"]
                and base.get(s, {}).get("model") == model]
        diff = [mine[s]["seconds"] - float(base[s]["seconds"]) for s in same]
        time_lines.append(
            f"| {model} | {len(b)}：{st.median(b) if b else '-'} | {len(a)}：{st.median(a) if a else '-'} | "
            + (f"{len(same)} 枚：{st.median(diff):+.0f}" if same else "-") + " |")
    loops = [d["loop_seconds"] for d in mine.values() if d["loop_seconds"] and not d["shared_with"]]

    text = [
        "# 適応分割（--geo_pos_max_segment_length 4）の効果：V2、評価画像 50 枚、n = 16、乱数 0",
        "",
        "V2 = outputs/main_v2/runs/V2_n16_s0。V2＋適応 = 同じ引数・同じ SAM3 のキャッシュ（コピー）に "
        "--geo_pos_max_segment_length 4（コードは expand_500/code、既定値 0 で V2 と同じ）。",
        "差は画像ごとの（V2＋適応 − V2）の平均 ± 標準誤差、p は両側 Wilcoxon 符号順位検定。"
        "R_out・R_elem の参照は main_v2 の主表と同じ。",
        "",
        "| 指標 | V2 | V2＋適応 | 差 | p | 画像数 |",
        "|---|---|---|---|---|---|",
        *lines,
        "",
        "## house の下の縁に沿った線（縁から 6 px 以内に点の 80% 以上がある線の本数）",
        "",
        "| 画像 | V2 | V2＋適応 | 前景マスクが下の縁に接する画素 |",
        "|---|---|---|---|",
        *border_lines,
        "",
        "画像：outputs/adaptive4_check/summary/house_border.png",
        "",
        "## 1 枚の時間（秒、壁時計、SAM3 はキャッシュ）",
        "",
        "V2 は main_v2 の記録（ほかの処理と GPU を共有していたかは不明）。V2＋適応は GPU を"
        "自分だけで使った回のみ。",
        "",
        "| GPU | V2：枚数：中央値 | V2＋適応：枚数：中央値 | 同じ画像・同じ GPU 型の差の中央値 |",
        "|---|---|---|---|",
        *time_lines,
        "",
        f"2,000 反復のループ（iter_2000 − iter_0000）の中央値：{st.median(loops) if loops else '-'} 秒"
        f"（{len(loops)} 枚）",
    ]
    (out / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "prepare":
        prepare()
    elif action == "worker":
        worker(sys.argv[2])
    elif action == "summary":
        summary()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
