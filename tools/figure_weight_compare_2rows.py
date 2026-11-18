"""2-row version of the comparison figure (tools/figure_weight_compare.py, not modified): the elephant row
removed, the cat (cat_691) and lion (lion_718) rows kept; columns, look and sizes as weight_compare.png.

Usage: python tools/figure_weight_compare_2rows.py   ->  outputs/figures_1118/weight_compare_2rows.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_weight_compare as fw  # noqa: E402

KEEP = ("cat_691", "lion_718")


def main():
    fw.ROWS = tuple(r for r in fw.ROWS if r[1] in KEEP)
    if [r[1] for r in fw.ROWS] != list(KEEP):
        raise SystemExit(f"rows: {[r[1] for r in fw.ROWS]}")
    out = fw.OUT / "weight_compare_2rows.png"
    if out.exists():
        raise SystemExit(f"{out} exists")
    print(out, fw.figure(out))


if __name__ == "__main__":
    main()
