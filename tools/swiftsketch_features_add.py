"""Image features for more npz copies (tools/swiftsketch_features.py for other lists; GPU).

    LIST SRC_ROOT DST_ROOT   copy SRC_ROOT/<class>/<file> to DST_ROOT/<class>/<file> with
                             CLIPMiddle_layer4_features added, for every "class file" line;
                             an existing copy is skipped, the source is only read

With --require_keys K..., a source without one of the keys stops the run (the V2 copies
need svg_16s / 24s / 32s of V2 first). Before every file the GPU ($CUDA_VISIBLE_DEVICES)
is checked; another user's process makes it exit with 3.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_features_add.py LIST SRC DST
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402

FEATURES_KEY = "CLIPMiddle_layer4_features"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("list")
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--require_keys", nargs="*", default=[])
    opts = parser.parse_args()
    rows = [line.split() for line in Path(opts.list).read_text().splitlines() if line.strip()]
    src, dst = Path(opts.src).resolve(), Path(opts.dst).resolve()  # before the chdir below
    todo = [(src / c / f, dst / c / f) for c, f in rows]
    todo = [(s, d) for s, d in todo if not d.exists()]
    print(f"{len(rows)} files, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    os.chdir(REPO / "SwiftSketch")
    sys.path.insert(0, str(REPO / "SwiftSketch"))
    import model.image_features_models as models
    import utils.sketch_utils as utils

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    features_model = models.CLIPMidlleFeutures(torch.device("cuda"), 3).to("cuda")
    for i, (src, dst) in enumerate(todo):
        others = other_users_on(gpu)
        if others:
            print(f"YIELD other users on {gpu}: {','.join(others)}", flush=True)
            return 3
        data = dict(np.load(src, allow_pickle=True))
        missing = [k for k in opts.require_keys if k not in data]
        if missing or FEATURES_KEY in data:
            raise SystemExit(f"{src}: missing {missing} or already has features")
        entry = utils.load_entry(str(src), features_key=FEATURES_KEY)
        with torch.no_grad():
            data[FEATURES_KEY] = features_model(utils.create_masked_image(entry["image"], entry["mask"])).cpu().numpy()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez_compressed(tmp, **data)
        os.replace(tmp, dst)
        if i % 50 == 0:
            print(f"{i + 1}/{len(todo)} {dst}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
