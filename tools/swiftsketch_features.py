"""Copies of the training / evaluation npz with the SwiftSketch image features added
(GPU). The source npz are only read.

    OUT/v2_teacher/<class>/<sample>.npz  outputs/teacher_v2/data (svg_16s / 24s / 32s of V2),
                                         the 1,200 images of outputs/teacher_v2/selection.txt
    OUT/cs_teacher/<class>/<sample>.npz  the original train/ npz (ControlSketch teacher), the
                                         880 "remaining" images per class of split.json
                                         (the 1,200 of selection.txt are among them)
    OUT/heldout/<class>/<sample>.npz     the original train/ npz of the 100 evaluation images
                                         per class (heldout_eval of split.json)

Each copy holds every key of its source plus CLIPMiddle_layer4_features, computed as
SwiftSketch/utils/get_features.py does (CLIP RN101 layer 4 of the image masked with
the npz mask). OUT/lists/{v2_1200, cs_1200, cs_880, heldout_600}.txt list "class
file" per line.

Resume per file: an existing copy is skipped. Before every file the GPU
($CUDA_VISIBLE_DEVICES) is checked; another user's process makes it exit with 3.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_features.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402
from teacher_v2 import CLASSES as TEACHER_CLASSES, OUT as TEACHER, SPLIT  # noqa: E402

OUT = REPO / "outputs/swiftsketch_data"
FEATURES_KEY = "CLIPMiddle_layer4_features"


def lists():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    root = Path(split["train_root"])
    selection = [line.split() for line in (TEACHER / "selection.txt").read_text().splitlines()]
    remaining, heldout = [], []
    for cls in TEACHER_CLASSES:
        entry = split["classes"][cls]
        names = sorted(p.name for p in (root / cls).glob("*.npz"))
        drop = set(entry["heldout_eval"]) | set(entry["confirm"])
        remaining += [(cls, n) for n in names if n not in drop]
        heldout += [(cls, n) for n in sorted(entry["heldout_eval"])]
    assert len(remaining) == 880 * len(TEACHER_CLASSES) and len(heldout) == 100 * len(TEACHER_CLASSES)
    assert set(map(tuple, selection)) <= set(remaining)
    return root, {"v2_1200": selection, "cs_1200": selection, "cs_880": remaining, "heldout_600": heldout}


def main():
    root, named = lists()
    (OUT / "lists").mkdir(parents=True, exist_ok=True)
    for name, rows in named.items():
        path = OUT / "lists" / f"{name}.txt"
        text = "".join(f"{c} {n}\n" for c, n in rows)
        if not path.exists():
            path.write_text(text)
        assert path.read_text() == text, path
    jobs = ([(TEACHER / "data" / c / n, OUT / "v2_teacher" / c / n) for c, n in named["v2_1200"]]
            + [(root / c / n, OUT / "cs_teacher" / c / n) for c, n in named["cs_880"]]
            + [(root / c / n, OUT / "heldout" / c / n) for c, n in named["heldout_600"]])
    todo = [(s, d) for s, d in jobs if not d.exists()]
    print(f"{len(jobs)} copies, {len(todo)} to do", flush=True)
    if not todo:
        return 0

    os.chdir(REPO / "SwiftSketch")
    sys.path.insert(0, str(REPO / "SwiftSketch"))
    import model.image_features_models as models
    import utils.sketch_utils as utils

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    device = torch.device("cuda")
    features_model = models.CLIPMidlleFeutures(device, 3).to(device)
    for i, (src, dst) in enumerate(todo):
        others = other_users_on(gpu)
        if others:
            print(f"YIELD other users on {gpu}: {','.join(others)}", flush=True)
            return 3
        entry = utils.load_entry(str(src), features_key=FEATURES_KEY)
        image = utils.create_masked_image(entry["image"], entry["mask"])
        with torch.no_grad():
            features = features_model(image).to("cpu").numpy()
        data = dict(np.load(src, allow_pickle=True))
        assert FEATURES_KEY not in data
        data[FEATURES_KEY] = features
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez_compressed(tmp, **data)
        os.replace(tmp, dst)
        if i % 200 == 0:
            print(f"{i + 1}/{len(todo)} {dst.relative_to(OUT)} {tuple(features.shape)}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
