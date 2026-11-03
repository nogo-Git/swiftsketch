"""Comparison with the optimization: V2 sketches for 120 images of the evaluation hold-out.

    select       per class 20 of the 100 hold-out images (outputs/data_split_20261027/
                 split.json heldout_eval), random.Random(f"{SEED}-opt-{class}").sample of the
                 sorted list -> OUT/selection.txt; copies of the original npz of all 600
                 hold-out images in OUT/inputs/<class>/ (the --target of the runs, never
                 written; the originals are only read) and OUT/sam3_rest.txt (the other 480)
    sam3 LIST    tools/teacher_v2.py sam3 with its output directory set to OUT (OUT/sam3,
                 OUT/runs/_semantic_cache), the same settings as the teacher data

The runs (object_sketching_table_v2.py --zero_order interior, mode d0b, beta 0.5, seed 0,
n = 16 / 24 / 32) go through ControlSketch/run_opt_compare_dist.sh. ControlSketch's sketches
of these images are svg_16s / 24s / 32s of the original npz. The SAM3 of the other 480
hold-out images is for the element recall of the evaluation.

Usage: python tools/opt_compare.py select | sam3 LIST
"""

import json
import random
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import teacher_v2  # noqa: E402

OUT = REPO / "outputs/opt_compare"
SEED = 20261103
PER_CLASS = 20


def select():
    split = json.loads(teacher_v2.SPLIT.read_text(encoding="utf-8"))
    root = Path(split["train_root"])
    chosen, rest = {}, []
    for cls in teacher_v2.CLASSES:
        heldout = sorted(split["classes"][cls]["heldout_eval"])
        chosen[cls] = sorted(random.Random(f"{SEED}-opt-{cls}").sample(heldout, PER_CLASS))
        rest += [(cls, name) for name in heldout if name not in chosen[cls]]
        (OUT / "inputs" / cls).mkdir(parents=True, exist_ok=True)
        for name in heldout:
            dest = OUT / "inputs" / cls / name
            if not dest.exists():
                shutil.copy2(root / cls / name, dest)
    (OUT / "selection.json").write_text(json.dumps(
        {"seed": SEED, "rule": "random.Random(f'{seed}-opt-{class}').sample(sorted(heldout_eval), 20)",
         "split": str(teacher_v2.SPLIT.relative_to(REPO)), "classes": chosen}, indent=2), encoding="utf-8")
    (OUT / "selection.txt").write_text("".join(f"{c} {n}\n" for c in teacher_v2.CLASSES for n in chosen[c]))
    (OUT / "sam3_rest.txt").write_text("".join(f"{c} {n}\n" for c, n in rest))
    print(f"{sum(map(len, chosen.values()))} images -> {OUT / 'selection.txt'}, {len(rest)} -> sam3_rest.txt")
    return 0


def main():
    if sys.argv[1:2] == ["select"]:
        return select()
    if sys.argv[1:2] == ["sam3"] and len(sys.argv) == 3:
        teacher_v2.OUT = OUT
        return teacher_v2.sam3_list(sys.argv[2])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
