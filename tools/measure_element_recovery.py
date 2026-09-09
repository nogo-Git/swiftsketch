"""Run only the segmentation stage and record what SAM3 returns per element.

This is verification 7.1: it counts recovery by whether SAM3 produced a mask,
before any stroke allocation, so budget pressure cannot hide the effect. No
optimisation runs and no VLM is called; the baseline enumerations come from the
cached runs.

The image and foreground mask are rebuilt with object_sketching.get_target, not
read from a run's input.png: input.png is written in the original coordinate
frame while the segmenter sees the reframed optimisation frame.

Run with conda run -n mysketch_env python tools/measure_element_recovery.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

DEFAULT_SAMPLES = ROOT / "SDXL_samples"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/element_recovery"
DEFAULT_SAM3_PYTHON = "/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sam3-python", default=DEFAULT_SAM3_PYTHON)
    parser.add_argument("--sam3-checkpoint-path", default="")
    parser.add_argument("--element-source", default="all")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument(
        "--no-union-area-check", action="store_true",
        help="reproduce the earlier behaviour, where the area ratio was "
             "checked per mask but not on their union",
    )
    parser.add_argument(
        "--no-verification-filter", action="store_true",
        help="send every element, including those inspected and found not to "
             "return the named part",
    )
    parser.add_argument(
        "--record-threshold", type=float, default=0.05,
        help="keep detections down to this score so absent elements carry one",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _make_args(target, class_name, work_dir):
    import torch

    import config as control_config

    args = control_config.build_parser().parse_args([])
    args.target = str(target)
    args.object_name = class_name
    args.output_dir = str(work_dir)
    args.target_is_dict = Path(target).suffix in (".npy", ".npz")
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.use_wandb = 0
    return args


def measure_image(target, class_name, image_id, enumeration, args_cli, work_dir):
    import object_sketching
    import run_environment
    import semantic_segmenter
    from element_targets import load_noun_phrase_rules, resolve_targets

    work_dir.mkdir(parents=True, exist_ok=True)
    args = _make_args(target, class_name, work_dir)
    started = time.time()
    object_sketching.get_target(args)
    prepare_seconds = time.time() - started

    class Named:
        def __init__(self, name):
            self.name = name

    qwen = [Named(name) for name in sorted(enumeration.get("vlm_raw", ()))]
    targets = resolve_targets(
        class_name, args_cli.element_source,
        qwen_components=qwen, rules=load_noun_phrase_rules(),
        verification={} if args_cli.no_verification_filter else None,
    )
    segmenter = semantic_segmenter.SAM3SubprocessSegmenter(
        sam3_python=args_cli.sam3_python,
        checkpoint_path=args_cli.sam3_checkpoint_path,
        confidence_threshold=args_cli.confidence_threshold,
        min_area_ratio=args.semantic_min_area_ratio,
        max_masks_per_part=args.semantic_max_masks_per_part,
        debug_dir=None,
        max_part_area_ratio=args.semantic_max_part_area_ratio,
        record_threshold=args_cli.record_threshold,
        max_record_masks=args.sam3_max_record_masks,
        union_area_check=not args_cli.no_union_area_check,
    )
    started = time.time()
    masks, records = segmenter.segment_parts_detailed(
        image=args.input_image,
        parts=[target_row["element_id"] for target_row in targets],
        foreground_mask=args.mask,
        object_name="",
        part_queries={
            row["element_id"]: row["noun_phrase"] for row in targets
        },
    )
    segment_seconds = time.time() - started

    rows = []
    for row in targets:
        record = records.get(row["element_id"], {})
        rows.append({
            **{key: row[key] for key in
               ("element_id", "noun_phrase", "source", "category", "weight",
                "thin")},
            "in_vlm_raw": row["element_id"] in enumeration.get("vlm_raw", ()),
            "in_vlm_kept": row["element_id"] in enumeration.get("vlm_kept", ()),
            "sam3_present": bool(record.get("sam3_present", False)),
            "sam3_detected": bool(record.get("sam3_detected", False)),
            "sam3_score": float(record.get("sam3_score", 0.0)),
            "n_detections": int(record.get("n_detections", 0)),
            "n_instances": int(record.get("n_instances", 0)),
            "mask_area": int(record.get("mask_area", 0)),
            "fg_area": int(record.get("fg_area", 0)),
            "area_ratio": float(record.get("area_ratio", 0.0)),
            "instance_area_ratios": list(record.get("instance_area_ratios", [])),
            "rejected": list(record.get("rejected", [])),
            "detections": list(record.get("detections", [])),
        })
    return {
        "class": class_name,
        "image_id": image_id,
        "host": run_environment.describe(),
        "element_source": args_cli.element_source,
        "confidence_threshold": args_cli.confidence_threshold,
        "record_threshold": args_cli.record_threshold,
        "union_area_check": not args_cli.no_union_area_check,
        "verification_filter": not args_cli.no_verification_filter,
        "n_targets": len(targets),
        "n_present": sum(row["sam3_present"] for row in rows),
        "prepare_seconds": round(prepare_seconds, 2),
        "segment_seconds": round(segment_seconds, 2),
        "elements": rows,
    }


def main(argv=None):
    args_cli = build_arg_parser().parse_args(argv)
    from predict_conditions import DEFAULT_CACHE, load_enumerations

    enumerations, _ = load_enumerations(DEFAULT_CACHE)
    output_dir = Path(args_cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_root = output_dir / "_work"

    keys = sorted(enumerations)
    if args_cli.classes:
        keys = [key for key in keys if key[0] in set(args_cli.classes)]
    if args_cli.limit:
        keys = keys[:args_cli.limit]

    done = 0
    for class_name, image_id in keys:
        out_path = output_dir / f"{class_name}__{image_id}.json"
        if out_path.is_file() and not args_cli.overwrite:
            print(f"SKIP {class_name}/{image_id}", flush=True)
            continue
        target = Path(args_cli.samples) / class_name / f"{image_id}.npz"
        if not target.is_file():
            print(f"MISSING {target}", flush=True)
            continue
        result = measure_image(
            target, class_name, image_id,
            {key: set(value) for key, value in
             enumerations[(class_name, image_id)].items()
             if key in ("vlm_raw", "vlm_kept")},
            args_cli, work_root / f"{class_name}__{image_id}",
        )
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        done += 1
        print(
            f"OK {class_name}/{image_id} targets={result['n_targets']} "
            f"present={result['n_present']} "
            f"prepare={result['prepare_seconds']}s "
            f"segment={result['segment_seconds']}s",
            flush=True,
        )
    print(f"measured {done} images into {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
