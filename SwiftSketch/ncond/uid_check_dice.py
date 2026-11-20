"""ncond/uid_check.py for ncond.train_n_dice (the GPU check by UID, tools/gpu_owner.py).

Usage (from SwiftSketch/): python -m ncond.uid_check_dice ncond.train_n_dice <its arguments>
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import gpu_owner  # noqa: E402

from ncond import train_n  # noqa: E402

MODULES = ("ncond.train_n_dice",)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit(f"usage: python -m ncond.uid_check_dice <{'|'.join(MODULES)}> ARGS")
    name = sys.argv.pop(1)
    train_n.other_users = gpu_owner.other_users_on  # TrainLoopN.should_yield reads the module's name
    return importlib.import_module(name).main()


if __name__ == "__main__":
    sys.exit(main())
