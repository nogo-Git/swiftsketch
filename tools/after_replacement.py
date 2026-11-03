"""After the 103 replacement teacher images (run_teacher_v2_add_sched.sh ALL_DONE): check them,
give the V2 copies image features, and let conditions (i)-(iii) start (detached, CPU except
the features worker).

1. check   for every line of outputs/teacher_v2/selection_v2_added.txt, the copy
           outputs/teacher_v2/data/<class>/<file> has the keys of the original npz (split.json
           train_root, only read), svg_16s / 24s / 32s equal to final_svg.svg of the V2 runs
           (runs/T<n>_s0/...), and every other key equal to the original
           -> outputs/teacher_v2/checks_add/verify.json; anything wrong: stop here
2. features tools/swiftsketch_features_add.py (the added images -> outputs/swiftsketch_data/
           v2_teacher, --require_keys svg_16s svg_24s svg_32s) on a GPU of
           outputs/teacher_v2/dist_add/pool_small_first.txt free on two scans in a row
           (300 s apart); a worker that yields (another user) is started again elsewhere
3. ready   every file of lists/v2_1200_v2.txt in v2_teacher with the three keys and the
           features -> outputs/swiftsketch_data/READY_selection_v2 (the training scheduler
           starts (i)-(iii))

Usage: setsid nohup python tools/after_replacement.py >> outputs/teacher_v2/checks_add/after.log 2>&1 < /dev/null &
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TV2 = REPO / "outputs/teacher_v2"
ADDED = TV2 / "selection_v2_added.txt"
ALL_DONE = TV2 / "dist_add/marks/ALL_DONE"
POOL = TV2 / "dist_add/pool_small_first.txt"
CHECKS = TV2 / "checks_add"
DATA = REPO / "outputs/swiftsketch_data"
DST = DATA / "v2_teacher"
READY = DATA / "READY_selection_v2"
SPLIT = REPO / "outputs/data_split_20261027/split.json"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
FEATURES_KEY = "CLIPMiddle_layer4_features"
KEYS3 = ("svg_16s", "svg_24s", "svg_32s")


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def rows(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def check():
    root = Path(json.loads(SPLIT.read_text())["train_root"])
    problems = []
    for cls, name in rows(ADDED):
        stem = Path(name).stem
        with np.load(root / cls / name, allow_pickle=True) as o, np.load(TV2 / "data" / cls / name, allow_pickle=True) as d:
            if set(o.files) | set(KEYS3) != set(d.files):
                problems.append(f"{cls}/{name}: keys {sorted(set(o.files) ^ set(d.files))}")
                continue
            for n in (16, 24, 32):
                svg = TV2 / f"runs/T{n}_s0/{cls}/{stem}/{stem}_{n}_strokes_T{n}_s0/final_svg.svg"
                if not svg.is_file() or str(d[f"svg_{n}s"]) != svg.read_text():
                    problems.append(f"{cls}/{name}: svg_{n}s differs from {svg}")
            for k in o.files:
                if k not in KEYS3 and not np.array_equal(o[k], d[k]):
                    problems.append(f"{cls}/{name}: {k} differs from the original")
    result = {"images": len(rows(ADDED)), "ok": not problems, "problems": problems,
              "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    CHECKS.mkdir(parents=True, exist_ok=True)
    (CHECKS / "verify.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def complete():
    for cls, name in rows(DATA / "lists/v2_1200_v2.txt"):
        path = DST / cls / name
        if not path.is_file():
            return False
    return True


def keys_ok():
    bad = []
    for cls, name in rows(DATA / "lists/v2_1200_v2.txt"):
        with np.load(DST / cls / name, allow_pickle=True) as d:
            if not set(KEYS3) | {FEATURES_KEY} <= set(d.files):
                bad.append(f"{cls}/{name}")
    return bad


def ssh(host, cmd, timeout=60):
    try:
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
                            "ConnectTimeout=10", host, cmd], capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def features():
    pool = rows(POOL)
    streak, current, stalled, last = {}, None, 0, -1
    while not complete():
        if current and not (ssh(current, "pgrep -af 'swiftsketch_features_add[.]py'") or "x").strip():
            have = sum((DST / c / n).is_file() for c, n in rows(ADDED))
            log(f"features worker on {current} gone ({have} of the added done)")
            stalled, last, current = (stalled + 1 if have == last else 0), have, None
            if stalled >= 2:
                raise SystemExit("two features workers in a row without progress; see features.log")
        if current is None:
            for host, uuid in pool:
                text = ssh(host, "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits; echo ===; "
                                 "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader")
                row = [r for r in (text or "").split("===")[0].splitlines() if r.startswith(uuid)]
                free = bool(row) and int(row[0].split(",")[1]) < 1024 and uuid not in text.split("===")[1]
                streak[uuid] = streak.get(uuid, 0) + 1 if free else 0
                if streak[uuid] >= 2:
                    ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {PY} tools/swiftsketch_features_add.py "
                              f"{ADDED} {TV2 / 'data'} {DST} --require_keys {' '.join(KEYS3)} "
                              f">> {CHECKS}/features.log 2>&1 < /dev/null &", timeout=30)
                    current, streak[uuid] = host, 0
                    log(f"features worker started on {host} {uuid}")
                    break
        time.sleep(300)


def main():
    while not ALL_DONE.exists():
        time.sleep(300)
    log("replacement ALL_DONE; checking")
    result = check()
    log(f"check: {'OK' if result['ok'] else 'NG'} {result['images']} images, {len(result['problems'])} problems")
    if not result["ok"]:
        return 1
    features()
    bad = keys_ok()
    if bad:
        log(f"v2_teacher incomplete: {len(bad)} files without the keys, e.g. {bad[:3]}")
        return 1
    READY.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log(f"READY {READY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
