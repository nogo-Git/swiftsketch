"""Replace the teacher images whose foreground mask touches the bottom edge, and choose
the validation images and the image list of the reference condition (no GPU).

    bottom share   share of the bottom row of the npz `mask` that is foreground, for every
                   training image of the 6 classes (bottom_share.csv)
    touching       bottom share >= TOUCH (0.5, as tools/teacher_v2_check2432.py)

1. removed    the images of outputs/teacher_v2/selection.txt that touch (removed_bottom_edge.txt)
2. added      per class as many images as were removed, from the 880 "remaining" images
              (split.json: not held out, not confirmation) minus selection.txt minus
              touching, random.Random(f"{SEED}-add-{class}").sample(sorted(pool), k)
              (selection_v2_added.txt); selection_v2.txt = selection.txt - removed + added
              (200 per class). selection.txt is left as it is.
3. validation 20 per class from the remaining images minus selection_v2.txt minus touching,
              random.Random(f"{SEED}-val-{class}") (outputs/swiftsketch_data/lists/validation_120.txt)
4. reference  the remaining images minus validation minus touching
              (outputs/swiftsketch_data/lists/cs_ref.txt); v2_1200_v2.txt and cs_1200_v2.txt
              are selection_v2.txt

Copies the added npz to outputs/teacher_v2/inputs/<class>/ (the pristine --target) and
outputs/teacher_v2/data/<class>/ (gets svg_16s / 24s / 32s); both must be new files.

Usage: python tools/teacher_v2_replace.py
"""

import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_v2 import CLASSES, OUT, SPLIT  # noqa: E402

DATA = OUT.parents[0] / "swiftsketch_data"
TOUCH = 0.5
SEED = 20261103
VAL_PER_CLASS = 20


def write_list(path, rows):
    text = "".join(f"{c} {n}\n" for c, n in rows)
    if path.exists():
        assert path.read_text() == text, f"{path} exists with other content"
    else:
        path.write_text(text)


def main():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    root = Path(split["train_root"])
    share_csv = OUT / "bottom_share.csv"
    if share_csv.exists():
        share = {(r["class"], r["file"]): float(r["bottom_share"]) for r in csv.DictReader(share_csv.open())}
    else:
        share = {}
        for cls in CLASSES:
            for p in sorted((root / cls).glob("*.npz")):
                mask = np.load(p, allow_pickle=True)["mask"] > 0
                share[(cls, p.name)] = float(mask[-1].mean())
        with share_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class", "file", "bottom_share"])
            w.writerows([c, n, f"{v:.4f}"] for (c, n), v in sorted(share.items()))
    touching = {k for k, v in share.items() if v >= TOUCH}

    selection = [tuple(line.split()) for line in (OUT / "selection.txt").read_text().splitlines()]
    removed = [k for k in selection if k in touching]
    added, validation, reference = [], [], []
    for cls in CLASSES:
        entry = split["classes"][cls]
        remaining = sorted(n for c, n in share if c == cls and n not in set(entry["heldout_eval"]) | set(entry["confirm"]))
        assert len(remaining) == entry["remaining"]
        chosen = {n for c, n in selection if c == cls}
        k = sum(1 for c, _ in removed if c == cls)
        pool = [n for n in remaining if n not in chosen and (cls, n) not in touching]
        new = sorted(random.Random(f"{SEED}-add-{cls}").sample(pool, k))
        added += [(cls, n) for n in new]
        teacher = (chosen - {n for c, n in removed if c == cls}) | set(new)
        assert len(teacher) == 200
        pool = [n for n in remaining if n not in teacher and (cls, n) not in touching]
        val = sorted(random.Random(f"{SEED}-val-{cls}").sample(pool, VAL_PER_CLASS))
        validation += [(cls, n) for n in val]
        reference += [(cls, n) for n in remaining if n not in set(val) and (cls, n) not in touching]
    removed_set, added_by = set(removed), {}
    selection_v2 = sorted([k for k in selection if k not in removed_set] + added,
                          key=lambda k: (CLASSES.index(k[0]), k[1]))
    assert len(selection_v2) == 1200 and not any(k in touching for k in selection_v2)

    write_list(OUT / "removed_bottom_edge.txt", removed)
    write_list(OUT / "selection_v2_added.txt", added)
    write_list(OUT / "selection_v2.txt", selection_v2)
    lists = DATA / "lists"
    write_list(lists / "v2_1200_v2.txt", selection_v2)
    write_list(lists / "cs_1200_v2.txt", selection_v2)
    write_list(lists / "validation_120.txt", validation)
    write_list(lists / "cs_ref.txt", reference)
    (OUT / "selection_v2.json").write_text(json.dumps({
        "touch": TOUCH, "seed": SEED, "removed": len(removed), "added": len(added),
        "per_class": {c: {"removed": sum(1 for x, _ in removed if x == c),
                          "validation": sum(1 for x, _ in validation if x == c),
                          "reference": sum(1 for x, _ in reference if x == c),
                          "touching_of_1000": sum(1 for x, _ in touching if x == c)} for c in CLASSES},
        "rule": {"added": "random.Random(f'{seed}-add-{class}').sample(sorted(remaining - selection - touching), k)",
                 "validation": "random.Random(f'{seed}-val-{class}').sample(sorted(remaining - selection_v2 - touching), 20)",
                 "reference": "remaining - validation - touching"}}, indent=2), encoding="utf-8")

    for kind in ("inputs", "data"):
        for cls, name in added:
            dest = OUT / kind / cls / name
            if dest.exists():
                raise SystemExit(f"{dest} exists")
            shutil.copy2(root / cls / name, dest)
    print(f"removed {len(removed)}, added {len(added)}, validation {len(validation)}, reference {len(reference)}")
    for cls in CLASSES:
        print(cls, sum(1 for c, _ in removed if c == cls), sum(1 for c, _ in reference if c == cls))
    return 0


if __name__ == "__main__":
    sys.exit(main())
