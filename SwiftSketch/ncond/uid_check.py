"""Run a training module of ncond with the GPU check by UID (tools/gpu_owner.py).

ncond/train_n.py (and train_refine_n.py, train_n_wpoints.py, train_refine_clip.py through it) checks the GPU every
--yield_every steps with train_n.other_users, which compares user names; here it is replaced by
gpu_owner.other_users_on (my own processes known by UID, so a failed name lookup does not make
the worker leave; a process whose UID cannot be read still does), then MODULE.main() runs with
the remaining arguments.

Usage (from SwiftSketch/): python -m ncond.uid_check ncond.train_refine_n <its arguments>
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import gpu_owner  # noqa: E402

from ncond import train_n  # noqa: E402

MODULES = ("ncond.train_n", "ncond.train_refine_n", "ncond.train_n_wpoints", "ncond.train_refine_clip")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit(f"usage: python -m ncond.uid_check <{'|'.join(MODULES)}> ARGS")
    name = sys.argv.pop(1)
    train_n.other_users = gpu_owner.other_users_on  # TrainLoopN.should_yield reads the module's name
    return importlib.import_module(name).main()


if __name__ == "__main__":
    sys.exit(main())
