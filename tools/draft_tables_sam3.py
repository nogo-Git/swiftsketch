"""SAM3 masks of the draft class tables (bird, cat, dog, lion) on training images.

For deciding the include column of configs/element_weights_draft/<class>.json.
Images: the first 20 per class, in file-name order, of
swiftsketch-controlsketch/controlsketch_var_data/train/<class>/ (the main
checkout's controlsketch_var_data/train has no lion).

Per image, through object_sketching_table_uniform.py (no Qwen) as far as the
renderer, with run_one's arguments (mode d0b, beta 0.5, seed 0; see
table_uniform_init_check.py) and the draft noun-phrase rules:

  pass A  every element of the draft table, include false ones too (a copy of the
          table with include true everywhere, OUT/tables_all/), n = 16. SAM3 runs
          here and fills the new cache OUT/runs/_semantic_cache.
  pass B  the draft table as it is, n = 16, 24, 32. The masks come from the cache
          (SAM3 does not run again); records the elements left after the contour
          within 4 px of the outline is removed (semantic_init,
          outline_overlap_tolerance 4) and each one's strokes.

One JSON per image under OUT/per_image/<class>/<sample>.json; an existing JSON is
skipped, so the work resumes per image. Workers share the images through claim
directories (OUT/claims/<sample>), one worker per GPU.

  worker --gpu UUID --host H --label L
      before every image: if a process of another user is on the GPU, exit 3
      (the image in progress is always finished first). An error in an image
      records it under OUT/fails/<sample> and exits 1; an image with 3 failures is
      skipped.

Usage (by draft_tables_sam3/scheduler.sh):
  CUDA_VISIBLE_DEVICES=UUID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python tools/draft_tables_sam3.py worker --gpu UUID --host H --label L
"""

import argparse
import contextlib
import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from table_uniform_init_check import CS, run_one_args  # noqa: E402

OUT = REPO / "outputs/draft_tables_sam3"
TRAIN = REPO.parent / "swiftsketch-controlsketch/controlsketch_var_data/train"
DRAFT = REPO / "configs/element_weights_draft"
CLASSES = ("bird", "cat", "dog", "lion")
PER_CLASS = 20
STROKES = (16, 24, 32)
MAX_FAILS = 3


def images():
    for cls in CLASSES:
        for path in sorted((TRAIN / cls).glob("*.npz"))[:PER_CLASS]:
            yield cls, path


def all_included_root():
    """Copies of the draft tables with every element included (pass A)."""
    root = OUT / "tables_all"
    root.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        table = json.loads((DRAFT / f"{cls}.json").read_text(encoding="utf-8"))
        for entry in table["elements"].values():
            entry["include"] = True
        path = root / f"{cls}.json"
        text = json.dumps(table, indent=2, ensure_ascii=False) + "\n"
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            tmp.rename(path)
    return root


def other_users_on(uuid):
    me = getpass.getuser()
    rows = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.splitlines()
    users = set()
    for row in rows:
        gpu, pid = [x.strip() for x in row.split(",")]
        if gpu != uuid:
            continue
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if user != me:
            users.add(user or "?")
    return sorted(users)


def build(target, cls, n, weight_root, run_dir, log):
    """get_target and load_renderer of object_sketching.py with run_one's arguments."""
    import object_sketching_table_uniform  # noqa: F401  (applies the table-uniform patches)
    import config
    import object_sketching

    sample = target.stem
    sys.argv = ["object_sketching.py"] + run_one_args(
        target, cls, n, run_dir / cls, f"{sample}_{n}_strokes_draft_n{n}_s0", OUT / "runs/_semantic_cache") + [
        "--element_weight_root", str(weight_root),
        "--noun_phrase_rules", str(DRAFT / "noun_phrase_rules.json")]
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        args = config.parse_arguments()
        inputs, mask = object_sketching.get_target(args)
        renderer = object_sketching.load_renderer(args, inputs, mask)
    return args, renderer, object_sketching


def one_image(cls, target, all_root, log):
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    from semantic_reference_cache import ReferenceCache  # noqa: F401

    # pass A: every element to SAM3
    args, renderer, _ = build(target, cls, 16, all_root, OUT / "runs/A", log)
    info = getattr(renderer, "semantic_cache_info", {}) or {}
    entry = OUT / "runs/_semantic_cache" / info["cache_hash"]
    seg_path = entry / f"segmentation_{info['segmentation_key']}.json"
    if not seg_path.is_file():
        raise RuntimeError(f"no segmentation in the cache ({seg_path}); SAM3 failed?")
    rows = json.loads(seg_path.read_text(encoding="utf-8"))["elements"]
    table = json.loads((all_root / f"{cls}.json").read_text(encoding="utf-8"))
    missing = [e for e in table["elements"] if e not in {r["element_id"] for r in rows}]
    if missing:
        raise RuntimeError(f"elements not segmented: {missing}")
    frame = {k: float(getattr(args, k)) for k in ("original_center_x", "original_center_y", "scale_w", "scale_h")
             if hasattr(args, k)}
    result = {
        "sample": target.stem, "class": cls, "target": str(target),
        "cache_hash": info["cache_hash"], "segmentation_key": info["segmentation_key"],
        "frame": frame,
        "elements": [{k: r[k] for k in ("element_id", "noun_phrase", "sam3_score", "sam3_detected", "sam3_present",
                                         "n_detections", "n_instances", "area_ratio", "rejected")} for r in rows],
        "allocation": {},
    }
    # pass B: the draft table as it is; masks from the cache
    for n in STROKES:
        args, renderer, object_sketching = build(target, cls, n, DRAFT, OUT / f"runs/B_n{n}", log)
        info = getattr(renderer, "semantic_cache_info", {}) or {}
        parts = [p for p in object_sketching.effective_parts(renderer, True) if p["name"] != "outline"]
        remaining = [p for p in (getattr(renderer, "semantic_part_contours", None) or {}) if p != "outline"]
        result["allocation"][str(n)] = {
            "segmented": not info.get("cache_hit", False),
            "duplicates_removed": info.get("duplicates_removed", []),
            "retained": [p["name"] for p in parts],
            "after_outline_4px": remaining,
            "K": len(remaining),
            "n_strokes": {p["name"]: p["n_strokes"] for p in parts},
            "zero_in_K": [p for p in remaining if next(q["n_strokes"] for q in parts if q["name"] == p) == 0],
            "outline_strokes": n - sum(p["n_strokes"] for p in parts),
        }
    return result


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
        except Exception as error:  # recorded, then the worker stops; the scheduler starts another later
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
        done_here += 1
        print(f"DONE {target.stem} {result['seconds']}s K16={result['allocation']['16']['K']}", flush=True)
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
