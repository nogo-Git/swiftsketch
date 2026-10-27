"""Evaluation hold-out of the six training classes, and the confirmation images (no GPU).

From the 1,000 training images of each class
(swiftsketch-controlsketch/controlsketch_var_data/train/<class>/), 100 are drawn
with a fixed seed. They are kept out of teacher training and out of the SAM3
checks of the class tables.

  bird, cat, dog, lion  the first 20 in file-name order were already used for the
                        SAM3 check of the draft tables (draft_tables_sam3.py), so
                        the 100 are drawn from the other 980; those 20 stay the
                        confirmation images
  elephant, fish        the 100 are drawn from all 1,000; the confirmation images
                        are the first 20 in file-name order that are not held out

File-name order is sorted() of the names (bird_1, bird_10, bird_100, ...), as in
draft_tables_sam3.images. The draw: numpy default_rng([SEED, class index in
CLASSES]).choice(pool, 100, replace=False), listed in file-name order.

Writes outputs/data_split_20261027/split.json and heldout_eval_100.txt
(class name per line). Refuses to overwrite a split that differs.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO.parent / "swiftsketch-controlsketch/controlsketch_var_data/train"
OUT = REPO / "outputs/data_split_20261027"
CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")
ALREADY_CONFIRM = ("bird", "cat", "dog", "lion")
SEED = 20261027
HELDOUT = 100
CONFIRM = 20


def split():
    result = {"seed": SEED, "train_root": str(TRAIN), "classes": {}}
    for index, cls in enumerate(CLASSES):
        names = sorted(p.name for p in (TRAIN / cls).glob("*.npz"))
        if len(names) != 1000:
            raise RuntimeError(f"{cls}: {len(names)} images, not 1000")
        first = names[:CONFIRM]
        pool = [n for n in names if n not in first] if cls in ALREADY_CONFIRM else names
        rng = np.random.default_rng([SEED, index])
        heldout = set(rng.choice(pool, HELDOUT, replace=False).tolist())
        confirm = first if cls in ALREADY_CONFIRM else [n for n in names if n not in heldout][:CONFIRM]
        assert not heldout & set(confirm)
        result["classes"][cls] = {
            "images": len(names),
            "heldout_eval": [n for n in names if n in heldout],
            "confirm": confirm,
            "remaining": len(names) - HELDOUT - CONFIRM,
        }
    return result


def main():
    result = split()
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    path = OUT / "split.json"
    if path.is_file() and path.read_text(encoding="utf-8") != text:
        print(f"{path} exists and differs; not overwritten", file=sys.stderr)
        return 1
    path.write_text(text, encoding="utf-8")
    (OUT / "heldout_eval_100.txt").write_text(
        "".join(f"{cls} {name}\n" for cls, entry in result["classes"].items() for name in entry["heldout_eval"]),
        encoding="utf-8")
    for cls, entry in result["classes"].items():
        print(cls, "heldout", len(entry["heldout_eval"]), "confirm", entry["confirm"][:3], "...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
