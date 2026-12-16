"""One live driver per run (the user's request of 12/16, after A1 was started twice): a lock file on /home,
<dir>/<run>.lock = {"run", "host", "pid", "started"}, made with an exclusive create. A driver takes it before it
starts training; if a lock is there and its process is alive (ps on its host over ssh: the PID runs a command
line holding the marker, e.g. "drive A1_layer2"), the new driver does not start. A lock whose process is gone is
replaced. When its host cannot be asked (ssh fails), the lock counts as alive: when in doubt, do not start.

    acquire(dir, run, marker) -> (True, lock) or (False, the holder's lock)
    release(dir, run)         removes the lock if this process holds it
    held_by(dir, run, pid)    True if the lock is this host's and names pid (train checks its parent driver)
"""

import json
import os
import socket
import subprocess
import time
from pathlib import Path


def path(d, run):
    return Path(d) / f"{run}.lock"


def read(d, run):
    try:
        return json.loads(path(d, run).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def alive(lock, marker, timeout=30):
    """True if lock's PID on lock's host runs a command line with marker (or the host cannot be asked)"""
    cmd = ["ps", "-o", "args=", "-p", str(lock["pid"])]
    if lock["host"] != socket.gethostname():
        cmd = ["ssh", "-n", "-o", "ConnectTimeout=8", lock["host"], " ".join(cmd)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return True
    if out.returncode not in (0, 1) or (out.returncode == 1 and out.stderr.strip()):
        return True  # ssh failed (255) or ps failed with a message: unknown, keep the lock
    return marker in out.stdout


def acquire(d, run, marker, alive_fn=alive):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    mine = {"run": run, "host": socket.gethostname(), "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    for _ in range(2):
        try:
            fd = os.open(path(d, run), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
        except FileExistsError:
            held = read(d, run)
            if held is None:  # being written by another driver this instant, or broken: do not start
                return False, {"run": run, "host": "?", "pid": "?", "started": "?"}
            if alive_fn(held, marker):
                return False, held
            path(d, run).unlink(missing_ok=True)  # stale: its driver is gone
            continue
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(mine) + "\n")
        return True, mine
    return False, read(d, run)


def held_by(d, run, pid):
    lock = read(d, run)
    return bool(lock) and lock["host"] == socket.gethostname() and int(lock["pid"]) == int(pid)


def release(d, run):
    if held_by(d, run, os.getpid()):
        path(d, run).unlink(missing_ok=True)
        return True
    return False
