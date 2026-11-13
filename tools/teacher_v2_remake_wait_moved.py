"""`teacher_v2_remake.py wait` for an expansion scheduler that moved to another host.

tools/teacher_v2_remake.py wait follows the expansion scheduler of 11/09 (pid 3145522 on
npalgpu03). On 2026-11-13 npalgpu03 was handed to another lab member and the scheduler
was restarted on npalgpu01 with expand_500/scheduler/pool_20261113.txt; this runs the
same wait with the new host and pid. The remake scheduler then starts on that host,
with the pool given here (default: pool_20261113.txt, which leaves out npalgpu03).

Usage (detached): python tools/teacher_v2_remake_wait_moved.py HOST PID [POOL]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_v2_remake as remake  # noqa: E402


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    remake.MAIN_HOST, remake.MAIN_PID = sys.argv[1], int(sys.argv[2])
    remake.SCHED_POOL = (Path(sys.argv[3]).resolve() if len(sys.argv) == 4
                         else remake.EXPAND / "scheduler/pool_20261113.txt")
    if not remake.SCHED_POOL.is_file():
        raise SystemExit(f"no pool {remake.SCHED_POOL}")
    return remake.wait()


if __name__ == "__main__":
    sys.exit(main())
