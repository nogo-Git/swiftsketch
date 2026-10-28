"""Teacher data with the v2 tables: images, SAM3 (pass a) and the svg_16s key (pass b).

Images: per training class 200 of the images of outputs/data_split_20261027/split.json
outside the evaluation hold-out and the confirmation images (the 880 "remaining"),
chosen with random.Random(SEED).sample from the sorted list; 1,200 in all. The
originals (split.json train_root) are only read:

    OUT/inputs/<class>/<sample>.npz   copy used as --target of every run, never
                                      written (the semantic cache is keyed by the
                                      bytes of the target, so n = 24 / 32 later
                                      find the same masks)
    OUT/data/<class>/<sample>.npz     copy whose svg_16s key gets the V2 sketch
                                      (the other keys are the original ones)

Pass a: SAM3 of the v2 table elements, with the arguments of run_one (mode d0b,
seed 0, n = 16) and the v2 wrapper's settings (configs/element_weights_v2,
its mask_verification, zero order interior), as far as the renderer (no
optimization), into the new cache OUT/runs/_semantic_cache.

Pass b runs ControlSketch/run_teacher_v2_dist.sh; `write` puts final_svg.svg of a
finished run into the svg_16s key of the OUT/data copy (a temporary file, then a
rename).

Usage:
    python tools/teacher_v2.py select           write OUT/selection.{txt,json}, copy the npz
    python tools/teacher_v2.py sam3 LIST        pass a (GPU) for the "class npz" lines of LIST in one
                                                process, OUT/sam3/<class>/<sample>.json per image; before
                                                every image, exit 3 if another user's process is on the
                                                GPU ($CUDA_VISIBLE_DEVICES)
    python tools/teacher_v2.py write NPZ SVG    svg_16s of OUT/data/<class>/<sample>.npz
"""

import argparse
import contextlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402
from table_uniform_init_check import CS, run_one_args  # noqa: E402

OUT = REPO / "outputs/teacher_v2"
SPLIT = REPO / "outputs/data_split_20261027/split.json"
V2 = REPO / "configs/element_weights_v2"
CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")
PER_CLASS = 200
SEED = 20261028
N = 16


def select():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    root = Path(split["train_root"])
    chosen = {}
    for cls in CLASSES:
        entry = split["classes"][cls]
        pool = sorted(set(p.name for p in (root / cls).glob("*.npz"))
                      - set(entry["heldout_eval"]) - set(entry["confirm"]))
        assert len(pool) == entry["remaining"], (cls, len(pool))
        chosen[cls] = sorted(random.Random(f"{SEED}-{cls}").sample(pool, PER_CLASS))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(
        {"seed": SEED, "rule": "random.Random(f'{seed}-{class}').sample(sorted(remaining), 200)",
         "split": str(SPLIT.relative_to(REPO)), "train_root": str(root), "classes": chosen},
        indent=2), encoding="utf-8")
    (OUT / "selection.txt").write_text("".join(f"{cls} {name}\n" for cls in CLASSES for name in chosen[cls]))
    for kind in ("inputs", "data"):
        for cls in CLASSES:
            (OUT / kind / cls).mkdir(parents=True, exist_ok=True)
            for name in chosen[cls]:
                dest = OUT / kind / cls / name
                if not dest.exists():
                    shutil.copy2(root / cls / name, dest)
    print(f"{sum(map(len, chosen.values()))} images -> {OUT / 'selection.txt'}")
    return 0


def sam3_list(path):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for line in Path(path).read_text().splitlines():
        cls, target = line.split()
        if (OUT / "sam3" / cls / f"{Path(target).stem}.json").is_file():
            continue
        others = other_users_on(gpu)
        if others:
            print(f"YIELD other users on {gpu}: {','.join(others)}", flush=True)
            return 3
        sam3(cls, target)
    return 0


def sam3(cls, target):
    target = Path(target).resolve()
    out = OUT / "sam3" / cls / f"{target.stem}.json"
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    import element_weight_table

    element_weight_table.DEFAULT_VERIFICATION_PATH = V2 / "mask_verification.json"
    import object_sketching_table_uniform as table_uniform

    table_uniform.set_zero_order("interior")
    import config
    import object_sketching

    start = time.time()
    run_dir = OUT / "runs/_sam3" / cls
    sys.argv = ["object_sketching.py"] + run_one_args(
        target, cls, N, run_dir, f"{target.stem}_{N}_strokes_sam3", OUT / "runs/_semantic_cache") + [
        "--element_weight_root", str(V2), "--noun_phrase_rules", str(V2 / "noun_phrase_rules.json")]
    log_path = OUT / "logs/sam3" / f"{target.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        args = config.parse_arguments()
        inputs, mask = object_sketching.get_target(args)
        renderer = object_sketching.load_renderer(args, inputs, mask)
    info = getattr(renderer, "semantic_cache_info", {}) or {}
    seg_path = OUT / "runs/_semantic_cache" / info["cache_hash"] / f"segmentation_{info['segmentation_key']}.json"
    if not seg_path.is_file():
        raise SystemExit(f"no segmentation in the cache ({seg_path}); SAM3 failed?")
    rows = json.loads(seg_path.read_text(encoding="utf-8"))["elements"]
    parts = [p for p in object_sketching.effective_parts(renderer, True) if p["name"] != "outline"]
    result = {"sample": target.stem, "class": cls, "target": str(target),
              "cache_hash": info["cache_hash"], "segmentation_key": info["segmentation_key"],
              "K": len(parts), "n_strokes_n16": {p["name"]: p["n_strokes"] for p in parts},
              "elements": [{k: r.get(k) for k in ("element_id", "sam3_score", "sam3_detected", "n_instances",
                                                  "area_ratio", "rejected")} for r in rows],
              "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "seconds": round(time.time() - start, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.rename(out)
    shutil.rmtree(run_dir / target.stem, ignore_errors=True)
    print(f"SAM3 {cls}/{target.stem} K={len(parts)} {result['seconds']}s", flush=True)


def write(target, svg):
    import numpy as np

    target = Path(target)
    dest = OUT / "data" / target.parent.name / target.name
    content = Path(svg).read_text()
    data = dict(np.load(dest, allow_pickle=True))
    if str(data.get(f"svg_{N}s", "")) == content:
        return 0
    data[f"svg_{N}s"] = content
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, dest)
    print(f"WROTE svg_{N}s {dest}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    s = sub.add_parser("sam3")
    s.add_argument("list")
    w = sub.add_parser("write")
    w.add_argument("target")
    w.add_argument("svg")
    opts = parser.parse_args()
    if opts.cmd == "select":
        return select()
    if opts.cmd == "sam3":
        return sam3_list(opts.list)
    return write(opts.target, opts.svg)


if __name__ == "__main__":
    sys.exit(main())
