"""SAM3 masks of every class-table element on the confirmation images (14 classes).

For reviewing the include column without the evaluation images. Images (20 per
class, outputs/data_split_20261027/split.json and confirm_data/):

  bird, cat, dog, lion      the 20 training images of draft_tables_sam3.py
  elephant, fish            the first 20 training images, in file-name order,
                            outside the evaluation hold-out
  the other eight classes   confirm_data/<class>/ (tools/make_confirm_data.py)

Tables: every element, include false ones too (copies with include true
everywhere, OUT/tables_all/), of configs/element_weights_draft/<class>.json for
the six training classes and configs/element_weights/<class>.json for the other
eight. The mask_verification exclusion (unreliable elements are never sent to the
segmenter) is switched off in this process, so those elements get masks too;
configs/mask_verification.json is not changed. Noun phrases:
configs/element_weights_draft/noun_phrase_rules.json.

Per image, as pass A of draft_tables_sam3.py: object_sketching_table_uniform.py
(no Qwen) as far as the renderer with run_one's arguments, n = 16, into the new
cache OUT/runs/_semantic_cache. One JSON per image under
OUT/per_image/<class>/<sample>.json (resumes per image); workers share the images
through claim directories, one worker per GPU; a confirmation image that does not
exist yet is skipped (the scheduler starts a worker again later).

  worker --gpu UUID --host H --label L
      before every image: if a process of another user is on the GPU, exit 3.
      An error records it under OUT/fails/<sample> and exits 1; an image with 3
      failures is skipped.
"""

import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import TRAIN, build, other_users_on  # noqa: E402
from table_uniform_init_check import CS  # noqa: E402

OUT = REPO / "outputs/confirm_tables_sam3"
SPLIT = REPO / "outputs/data_split_20261027/split.json"
CONFIRM = REPO / "confirm_data"
DRAFT = REPO / "configs/element_weights_draft"
TABLES = REPO / "configs/element_weights"
TRAIN_CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")
OTHER_CLASSES = ("airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot")
CLASSES = TRAIN_CLASSES + OTHER_CLASSES
PER_CLASS = 20
MAX_FAILS = 3


def images():
    """(class, path) of the confirmation images that exist so far, in file-name order."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))["classes"]
    for cls in TRAIN_CLASSES:
        for name in split[cls]["confirm"]:
            yield cls, TRAIN / cls / name
    for cls in OTHER_CLASSES:
        for path in sorted((CONFIRM / cls).glob(f"{cls}_*.npz"))[:PER_CLASS]:
            yield cls, path


def source_table(cls):
    return (DRAFT if cls in TRAIN_CLASSES else TABLES) / f"{cls}.json"


def all_included_root():
    root = OUT / "tables_all"
    root.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        table = json.loads(source_table(cls).read_text(encoding="utf-8"))
        for entry in table["elements"].values():
            entry["include"] = True
        path = root / f"{cls}.json"
        text = json.dumps(table, indent=2, ensure_ascii=False) + "\n"
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            tmp.rename(path)
    return root


def one_image(cls, target, all_root, log):
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    import element_targets
    import draft_tables_sam3

    element_targets.load_mask_verification = lambda path=None: {}
    draft_tables_sam3.OUT = OUT  # build() writes its runs and cache under OUT
    args, renderer, _ = build(target, cls, 16, all_root, OUT / "runs/A", log)
    info = getattr(renderer, "semantic_cache_info", {}) or {}
    entry = OUT / "runs/_semantic_cache" / info["cache_hash"]
    seg_path = entry / f"segmentation_{info['segmentation_key']}.json"
    if not seg_path.is_file():
        raise RuntimeError(f"no segmentation in the cache ({seg_path}); SAM3 failed?")
    rows = json.loads(seg_path.read_text(encoding="utf-8"))["elements"]
    table = json.loads((all_root / f"{cls}.json").read_text(encoding="utf-8"))
    missing = [e for e in table["elements"] if e not in {r["element_id"] for r in rows}]
    frame = {k: float(getattr(args, k)) for k in ("original_center_x", "original_center_y", "scale_w", "scale_h")
             if hasattr(args, k)}
    return {
        "sample": target.stem, "class": cls, "target": str(target),
        "cache_hash": info["cache_hash"], "segmentation_key": info["segmentation_key"],
        "frame": frame,
        # elements the noun-phrase dedup folded into another one (never segmented)
        "not_segmented": missing,
        "elements": [{k: r.get(k) for k in ("element_id", "noun_phrase", "sam3_score", "sam3_detected", "sam3_present",
                                             "n_detections", "n_instances", "area_ratio", "rejected")} for r in rows],
    }


def worker(opts):
    all_root = all_included_root()
    host = socket.gethostname()
    done_here = 0
    for cls, target in images():
        out = OUT / "per_image" / cls / f"{target.stem}.json"
        fails = OUT / "fails" / target.stem
        if out.is_file() or (fails.is_file() and len(fails.read_text().splitlines()) >= MAX_FAILS):
            continue
        others = other_users_on(opts.gpu)
        if others:
            print(f"YIELD other users on {opts.gpu}: {','.join(others)} after {done_here} images", flush=True)
            return 3
        claim = OUT / "claims" / target.stem
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        (claim / "owner").write_text(f"{host} {os.getpid()} {opts.gpu}\n")
        log_path = OUT / "logs/images" / f"{target.stem}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            with log_path.open("a", encoding="utf-8") as log:
                result = one_image(cls, target, all_root, log)
        except Exception as error:
            fails.parent.mkdir(parents=True, exist_ok=True)
            with fails.open("a") as f:
                f.write(f"{time.strftime('%m-%d %H:%M:%S')} {host} {opts.gpu} {type(error).__name__}: {error}\n")
            shutil.rmtree(claim, ignore_errors=True)
            print(f"FAIL {target.stem}: {type(error).__name__}: {error}", flush=True)
            return 1
        result.update(gpu={"host": opts.host or host, "uuid": opts.gpu, "model": opts.label},
                      seconds=round(time.time() - start, 1))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.rename(out)
        shutil.rmtree(claim, ignore_errors=True)
        done_here += 1
        print(f"DONE {target.stem} {result['seconds']}s", flush=True)
    print(f"NOTHING_LEFT after {done_here} images", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--gpu", required=True)
    w.add_argument("--host", default="")
    w.add_argument("--label", default="")
    sub.add_parser("list")
    opts = parser.parse_args()
    if opts.cmd == "list":
        for cls, target in images():
            print(cls, target)
        return 0
    return worker(opts)


if __name__ == "__main__":
    sys.exit(main())
