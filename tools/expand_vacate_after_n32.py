"""Stop expansion workers on given GPUs once their current image is in its n = 32 sketch.

The worker (teacher_v2_expand_run.py) checks ROOT/vacate/<uuid>.json before every
stroke count and at the start of each sketch; after a sketch it saves completed.json
and exits when the file exists. Written while the n = 32 optimization is running, the
file lets the worker finish n = 16, 24 and 32 of its image on the same GPU and then
exit; the NPZ and features of that image are completed by the next worker (resume).

Per GPU: the image of the last CLAIM in ROOT/workers/<host>_<uuid>.log is "in n = 32"
when its n = 24 completed.json exists, its n = 32 completed.json does not, and
ROOT/logs/<class>/<stem>_n32.log shows optimization progress written in the last
FRESH seconds. The script waits until every given worker process has exited.

Usage (detached):
    setsid nohup python tools/expand_vacate_after_n32.py npalgpu03:GPU-... npalgpu08:GPU-... \
        >> OUT/vacate_after_n32.log 2>&1 < /dev/null &
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/teacher_v2/expand_500"
POLL = 30
FRESH = 120


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def current_claim(host, uuid):
    lines = (ROOT / "workers" / f"{host}_{uuid}.log").read_text().splitlines()
    claims = [line.split()[1] for line in lines if line.startswith("CLAIM ")]
    if not claims:
        return None
    cls, name = claims[-1].split("/")
    return cls, Path(name).stem


def stage_dir(cls, stem, n):
    tag = f"T{n}_s0_adaptive4"
    return ROOT / "runs" / tag / cls / stem / f"{stem}_{n}_strokes_{tag}"


def in_n32(cls, stem):
    progress = ROOT / "logs" / cls / f"{stem}_n32.log"
    return ((stage_dir(cls, stem, 24) / "completed.json").exists()
            and not (stage_dir(cls, stem, 32) / "completed.json").exists()
            and progress.exists() and time.time() - progress.stat().st_mtime < FRESH
            and "it/s" in progress.read_text(errors="replace")[-4000:])


def worker_alive(host, uuid):
    out = subprocess.run(["timeout", "30", "ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                          "ps -u $USER -o args="], capture_output=True, text=True)
    if out.returncode != 0:
        return True  # unknown: keep waiting
    return any("teacher_v2_expand_run.py worker" in a and f"--gpu {uuid}" in a for a in out.stdout.splitlines())


def main():
    targets = [tuple(arg.split(":", 1)) for arg in sys.argv[1:]]
    if not targets:
        raise SystemExit(__doc__)
    pending = dict.fromkeys(targets)
    log(f"START {targets}")
    while pending:
        for host, uuid in list(pending):
            vacate = ROOT / "vacate" / f"{uuid}.json"
            if not worker_alive(host, uuid):
                log(f"EXITED {host} {uuid} (last claim {current_claim(host, uuid)})")
                del pending[(host, uuid)]
                continue
            if vacate.exists():
                continue
            claim = current_claim(host, uuid)
            if claim and in_n32(*claim):
                tmp = vacate.with_suffix(".tmp")
                tmp.write_text(json.dumps({
                    "gpu": uuid, "reason": "not in gpu_pool_20261026_v2.txt; removed 2026-11-09",
                    "policy": "finish_current_sketch_then_exit",
                    "image": "/".join(claim), "written_utc": datetime.now(timezone.utc).isoformat()}))
                tmp.replace(vacate)
                log(f"VACATE {host} {uuid} during n=32 of {'/'.join(claim)}")
        time.sleep(POLL)
    log("ALL_EXITED")


if __name__ == "__main__":
    main()
