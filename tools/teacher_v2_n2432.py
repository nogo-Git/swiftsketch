"""svg_24s / svg_32s of the teacher data with the v2 tables (tools/teacher_v2.py write
with the stroke count as an argument; tools/teacher_v2.py is left as committed).

Usage:
    python tools/teacher_v2_n2432.py write N NPZ SVG   svg_{N}s of OUT/data/<class>/<sample>.npz
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_v2  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("n", type=int, choices=(24, 32))
    w.add_argument("target")
    w.add_argument("svg")
    opts = parser.parse_args()
    teacher_v2.N = opts.n
    return teacher_v2.write(opts.target, opts.svg)


if __name__ == "__main__":
    sys.exit(main())
