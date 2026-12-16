"""Evaluations of memorize50_fine / memorize50_arch written on the local disk (the user's request of 12/16: /home
was slow): an evaluation runs with memorize50's OUT pointed at a mirror on this host's disk, whose inputs are
symlinks to the outputs on /home (lists, runs: the data cache and the weights); its images (gen, onestep) stay
local, only the small results go to /home (the done marker; tloss writes its JSON to /home as before). The score
runs on one host in a mirror that links the other hosts' / earlier outputs, and its results are then rsynced to
/home without the symlinks.

    mirror(home, local)            local/{lists,runs} -> home/{lists,runs}
    link_missing(home, local, sub) each home/sub/<a>/<b> not in local/sub/<a>/<b>: a symlink
    publish(local, home)           rsync -a --no-links local/ home/
"""

import os
import subprocess
from pathlib import Path


def mirror(home, local, links=("lists", "runs")):
    local = Path(local)
    local.mkdir(parents=True, exist_ok=True)
    for name in links:
        link = local / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(Path(home) / name)
    return local


def link_missing(home, local, sub):
    """symlinks in local/sub for the entries (two levels: <cond>/<item>, or one for files) only on home"""
    made = 0
    src = Path(home) / sub
    if not src.is_dir():
        return 0
    for a in sorted(src.iterdir()):
        if a.is_dir():
            (Path(local) / sub / a.name).mkdir(parents=True, exist_ok=True)
            for b in sorted(a.iterdir()):
                dst = Path(local) / sub / a.name / b.name
                if not dst.exists() and not dst.is_symlink():
                    dst.symlink_to(b)
                    made += 1
        else:
            dst = Path(local) / sub / a.name
            if not dst.exists() and not dst.is_symlink():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(a)
                made += 1
    return made


def publish(local, home):
    subprocess.run(["rsync", "-a", "--no-links", f"{Path(local)}/", f"{Path(home)}/"], check=True)


def pull(host, path):
    """rsync host:path/ path/ (another host's local evaluations into this one's)"""
    if host == os.uname().nodename:
        return
    Path(path).mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--no-links", f"{host}:{path}/", f"{path}/"], check=True)


# ---------------------------------------------------------------- memorize50_arch (the 35K of (a), 12/16)

ARCH_LOCAL = Path(os.environ.get("ARCH_LOCAL", "/tmp/takei_memorize50_arch"))


def arch_steps(ma, extra):
    ma.m.STEPS = tuple(sorted(set(ma.m.STEPS) | {extra}))
    ma.m.G1_STEPS = tuple(sorted(set(ma.m.G1_STEPS) | {extra}))


def arch_eval(cond, step):
    """memorize50_arch evalstep with the images on this host's disk, the done marker on /home"""
    import memorize50_arch as ma

    arch_steps(ma, step)
    home = ma.OUT
    local = mirror(home, ARCH_LOCAL)
    ma.m.OUT = local
    ma.m.done_path = lambda c, s: home / "done" / f"{c}_s{s}.json"
    return ma.evalstep(cond, step)


def arch_score(step):
    """memorize50_arch score in the local mirror (the /home outputs linked), then rsynced to /home"""
    import memorize50_arch as ma

    arch_steps(ma, step)
    home = ma.OUT
    local = mirror(home, ARCH_LOCAL)
    for sub in ("gen", "onestep", "done", "tloss"):
        link_missing(home, local, sub)
    ma.OUT = ma.m.OUT = local
    try:
        code = ma.score()
    finally:
        ma.OUT = ma.m.OUT = home
    publish(local, home)
    return code


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cmd, *args = sys.argv[1:]
    if cmd == "arch_eval":
        sys.exit(arch_eval(args[0], int(args[1])))
    if cmd == "arch_score":
        sys.exit(arch_score(int(args[0])))
    raise SystemExit(__doc__)
