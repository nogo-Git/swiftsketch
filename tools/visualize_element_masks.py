"""Overlay SAM3 element masks on the image the segmenter actually sees.

Used to judge whether a mask that clears the area filter is the named part or
the whole object: the area ratio alone cannot separate "the walls of a gabled
house" from "the whole house".

Run with conda run -n mysketch_env python tools/visualize_element_masks.py.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

DEFAULT_SPECS = (
    "house:walls:0.3", "horse:head:0.3", "airplane:cockpit:0.3",
    "house:roof:0.5", "rabbit:head:0.5",
)
DEFAULT_OUTPUT = ROOT / "outputs/analysis/mask_overlays"
PANEL = 320


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS),
                        help="class:element:threshold")
    parser.add_argument("--samples", default=str(ROOT / "SDXL_samples"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--sam3-python",
        default="/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python")
    parser.add_argument("--max-images", type=int, default=5)
    return parser


def _panel(image_rgb, mask, caption):
    canvas = image_rgb.copy()
    if mask is not None and mask.any():
        tint = canvas.copy()
        tint[mask > 0] = (0.35 * tint[mask > 0] + 0.65 * np.array(
            [255, 40, 40], dtype=np.float32)).astype(np.uint8)
        canvas = tint
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, (255, 255, 0), 2)
    canvas = cv2.resize(canvas, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
    bar = np.zeros((34, PANEL, 3), dtype=np.uint8)
    cv2.putText(bar, caption[:44], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (255, 255, 255), 1, cv2.LINE_AA)
    if len(caption) > 44:
        cv2.putText(bar, caption[44:88], (4, 29), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([canvas, bar])


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    import object_sketching
    import semantic_segmenter
    from element_targets import load_noun_phrase_rules, noun_phrase
    from measure_element_recovery import _make_args
    from predict_conditions import DEFAULT_CACHE, load_enumerations

    enumerations, _ = load_enumerations(DEFAULT_CACHE)
    rules = load_noun_phrase_rules()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work = output_dir / "_work"

    by_run = defaultdict(list)
    for spec in args.specs:
        class_name, element_id, threshold = spec.split(":")
        by_run[(class_name, float(threshold))].append(element_id)

    panels = defaultdict(list)
    for (class_name, threshold), elements in sorted(by_run.items()):
        images = sorted(
            image for klass, image in enumerations if klass == class_name
        )[:args.max_images]
        for image_id in images:
            target = Path(args.samples) / class_name / f"{image_id}.npz"
            run_dir = work / f"{class_name}__{image_id}"
            run_dir.mkdir(parents=True, exist_ok=True)
            run_args = _make_args(target, class_name, run_dir)
            object_sketching.get_target(run_args)
            image_rgb = np.array(run_args.input_image.convert("RGB"))

            segmenter = semantic_segmenter.SAM3SubprocessSegmenter(
                sam3_python=args.sam3_python,
                confidence_threshold=threshold,
                min_area_ratio=run_args.semantic_min_area_ratio,
                max_masks_per_part=run_args.semantic_max_masks_per_part,
                debug_dir=None,
                max_part_area_ratio=run_args.semantic_max_part_area_ratio,
                record_threshold=threshold,
                max_record_masks=run_args.sam3_max_record_masks,
            )
            masks, records = segmenter.segment_parts_detailed(
                image=run_args.input_image, parts=elements,
                foreground_mask=run_args.mask, object_name="",
                part_queries={
                    name: noun_phrase(name, class_name, rules)
                    for name in elements
                },
            )
            for element_id in elements:
                record = records.get(element_id, {})
                mask = masks.get(element_id)
                mask_np = None
                if mask is not None:
                    mask_np = np.asarray(mask) > 0
                    if mask_np.shape != image_rgb.shape[:2]:
                        mask_np = cv2.resize(
                            mask_np.astype(np.uint8),
                            (image_rgb.shape[1], image_rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 0
                caption = (
                    f"{image_id} s={record.get('sam3_score', 0):.2f} "
                    f"ar={record.get('area_ratio', 0):.2f} "
                    f"n={record.get('n_instances', 0)}"
                    f"{'' if mask_np is not None else ' ABSENT'}"
                )
                panels[(class_name, element_id, threshold)].append(
                    _panel(image_rgb, mask_np, caption))
                print(f"  {class_name}/{element_id} {image_id} "
                      f"score={record.get('sam3_score', 0):.3f} "
                      f"area_ratio={record.get('area_ratio', 0):.3f}",
                      flush=True)

    for (class_name, element_id, threshold), tiles in sorted(panels.items()):
        sheet = np.hstack(tiles)
        header = np.zeros((30, sheet.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, f"{class_name}/{element_id}  threshold {threshold}",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 1,
                    cv2.LINE_AA)
        sheet = np.vstack([header, sheet])
        name = f"{class_name}_{element_id}_t{int(threshold * 100):03d}.png"
        cv2.imwrite(str(output_dir / name), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"wrote {output_dir / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
