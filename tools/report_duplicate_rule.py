"""What the per-image duplicate rule removes, over the stage-1 D0b images.

Runs the production path (semantic_pipeline.prepare_auto_semantic_data) on a
copy of the stage-1 cache. Elements the old duplicate_of verdicts kept away
from the segmenter are segmented once and appended; every other mask stays
byte-identical to what the stage-1 runs used. The resulting cache is meant to
seed the reruns, so every phase sees the same masks.

Writes, under --output-dir:
  duplicate_rule_removed.csv    image, kept, removed, IoU, both scores
  duplicate_rule_vs_verdicts.csv  every old duplicate_of pair and what the rule keeps
  duplicate_rule_near.csv       pairs with 0.8 <= IoU < threshold
  duplicate_rule_elements.json  per image: sent, present, retained elements
                                and their weights next to stage 1
  changed_images.txt            images whose element set or weights change
"""

import argparse
import csv
import glob
import itertools
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import semantic_pipeline  # noqa: E402
from element_weight_table import load_mask_verification  # noqa: E402

DEFAULT_RUNS = Path.home() / "sketch/swiftsketch/ControlSketch/output_stage1"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(DEFAULT_RUNS),
                        help="stage-1 root holding D0b runs and _semantic_cache")
    parser.add_argument("--cache-dir", required=True,
                        help="where the augmented cache is built (copied from "
                             "the stage-1 cache on first use)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float,
                        default=semantic_pipeline.DEFAULT_DUPLICATE_IOU)
    parser.add_argument("--near", type=float, default=0.8)
    return parser


class RunArgs:
    def __init__(self, config, cache_dir, output_dir, threshold):
        self.__dict__.update(config)
        self.cache_dir = str(cache_dir)
        self.output_dir = str(output_dir)
        self.rebuild_reference = False
        self.duplicate_mask_iou = threshold


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    runs = Path(args.runs)
    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        shutil.copytree(runs / "_semantic_cache", cache_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    verdicts = {
        key: row for key, row in load_mask_verification().items()
        if row.get("status") == "duplicate_of"
    }

    removed_rows, near_rows, verdict_rows, per_image = [], [], [], {}
    for run in sorted(glob.glob(str(runs / "D0b/*/*/*_D0b"))):
        run = Path(run)
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        config = np.load(run / "config.npy", allow_pickle=True).item()
        with tempfile.TemporaryDirectory() as scratch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_args = RunArgs(config, cache_dir, scratch, args.threshold)
            enumeration, _, cache, info = (
                semantic_pipeline.prepare_auto_semantic_data(
                    run_args, run_args.input_image, run_args.mask, "cpu",
                )
            )
        cls, image_id = meta["class"], meta["image_id"]
        rows = {row["element_id"]: row
                for row in cache.load_segmentation()["elements"]}
        masks = {name: np.asarray(mask) > 0
                 for name, mask in cache.load_masks().items() if name in rows}
        present = [name for name in rows if name in masks]
        retained = [component.name for component in enumeration.components]
        weights = {c.name: c.weight for c in enumeration.components}
        stage1 = {part["name"]: part["weight"] for part in meta["sam_retained_parts"]}
        changed = set(weights) != set(stage1) or any(
            abs(weights[name] - stage1[name]) > 1e-9 for name in weights
        )
        per_image[image_id] = {
            "class": cls, "sent": list(rows), "present": present,
            "retained": retained, "stage1_retained": list(stage1),
            "weights": weights, "stage1_weights": stage1, "changed": changed,
            "duplicates_removed": info["duplicates_removed"],
        }
        for pair in info["duplicates_removed"]:
            removed_rows.append({
                "class_name": cls, "image_id": image_id,
                "kept": pair["kept"], "removed": pair["removed"],
                "iou": round(pair["iou"], 3),
                "kept_score": round(pair["kept_score"], 3),
                "removed_score": round(pair["removed_score"], 3),
                "kept_weight": pair["kept_weight"],
                "removed_weight": pair["removed_weight"],
                "applied_weight": pair["applied_weight"],
            })
        for first, second in itertools.combinations(present, 2):
            union = int((masks[first] | masks[second]).sum())
            iou = int((masks[first] & masks[second]).sum()) / union if union else 0.0
            if args.near <= iou < args.threshold:
                near_rows.append({
                    "class_name": cls, "image_id": image_id,
                    "a": first, "b": second, "iou": round(iou, 3),
                    "a_score": round(rows[first]["sam3_score"], 3),
                    "b_score": round(rows[second]["sam3_score"], 3),
                    "area_a": int(masks[first].sum()),
                    "area_b": int(masks[second].sum()),
                })
        for key, verdict in verdicts.items():
            v_cls, element = key.split("/")
            if v_cls != cls:
                continue
            target = verdict.get("target")
            both = element in masks and target in masks
            union = int((masks[element] | masks[target]).sum()) if both else 0
            verdict_rows.append({
                "class_name": cls, "image_id": image_id,
                "old_removed": element, "old_kept": target,
                "iou": round(int((masks[element] & masks[target]).sum()) / union, 3)
                if union else "",
                "element_score": round(rows.get(element, {}).get("sam3_score", 0.0), 3),
                "target_score": round(rows.get(target, {}).get("sam3_score", 0.0), 3),
                "rule_keeps": ",".join(
                    name for name in (element, target) if name in retained
                ) or "neither",
            })
        print(f"{image_id:12s} present={len(present)} retained={len(retained)} "
              f"removed={len(info['duplicates_removed'])}", flush=True)

    def write(name, rows, fields):
        with (out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write("duplicate_rule_removed.csv", removed_rows,
          ["class_name", "image_id", "kept", "removed", "iou",
           "kept_score", "removed_score", "kept_weight", "removed_weight",
           "applied_weight"])
    write("duplicate_rule_vs_verdicts.csv", verdict_rows,
          ["class_name", "image_id", "old_removed", "old_kept", "iou",
           "element_score", "target_score", "rule_keeps"])
    write("duplicate_rule_near.csv", near_rows,
          ["class_name", "image_id", "a", "b", "iou", "a_score", "b_score",
           "area_a", "area_b"])
    (out / "duplicate_rule_elements.json").write_text(
        json.dumps(per_image, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    changed = [image for image, row in per_image.items() if row["changed"]]
    # The phase-1 rerun list: element set or weights differ from stage 1.
    (out / "changed_images.txt").write_text(
        "".join(f"{image}\n" for image in changed), encoding="utf-8"
    )
    print(f"removed={len(removed_rows)} near={len(near_rows)} "
          f"images_changed={len(changed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
