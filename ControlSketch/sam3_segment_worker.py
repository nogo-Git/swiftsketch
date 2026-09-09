import argparse
import json
import os
import sys
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parts_json", required=True)
    parser.add_argument("--checkpoint_path", default="")
    parser.add_argument("--confidence_threshold", type=float, default=0.5)
    parser.add_argument(
        "--record_threshold", type=float, default=None,
        help="keep detections down to this score so a present=false element "
             "still carries a number. Defaults to the confidence threshold, "
             "which reproduces the historical output exactly.",
    )
    parser.add_argument(
        "--max_record_masks", type=int, default=8,
        help="masks stored per prompt, highest scoring first. Scores are stored "
             "for every detection above the record threshold regardless.",
    )
    args = parser.parse_args()

    record_threshold = (
        args.confidence_threshold if args.record_threshold is None
        else min(args.record_threshold, args.confidence_threshold)
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_sam3_repo = os.path.join(script_dir, "sam3")
    if os.path.isdir(os.path.join(local_sam3_repo, "sam3")):
        sys.path.insert(0, local_sam3_repo)

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    with open(args.parts_json, "r", encoding="utf-8") as f:
        parts = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inference_context = (
        lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else nullcontext()
    )
    checkpoint_path = args.checkpoint_path or None

    model = build_sam3_image_model(
        device=device,
        checkpoint_path=checkpoint_path,
        load_from_HF=checkpoint_path is None,
    )
    model.eval()

    processor = Sam3Processor(
        model,
        device=device,
        confidence_threshold=record_threshold,
    )

    image = Image.open(args.image).convert("RGB")
    # The image is encoded once and reused for every prompt.
    with inference_context():
        state = processor.set_image(image)

    save_dict = {}
    meta = {
        "confidence_threshold": float(args.confidence_threshold),
        "record_threshold": float(record_threshold),
        "parts": {},
    }

    for item in parts:
        part = item["part"]
        prompt = item["prompt"]

        with inference_context():
            output = processor.set_text_prompt(state=state, prompt=prompt)

        masks = output.get("masks")
        boxes = output.get("boxes")
        scores = output.get("scores")

        if masks is None or len(masks) == 0:
            meta["parts"][part] = {
                "prompt": prompt, "num_detections": 0, "scores": [],
                "max_score": 0.0,
            }
            continue

        masks = masks.detach().cpu()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        scores_cpu = scores.detach().to(torch.float32).cpu()
        boxes_np = boxes.detach().to(torch.float32).cpu().numpy()

        # Detections keep their query order, which is what the production
        # selection walks. Store the highest scoring ones and the index each
        # came from so that order can be rebuilt.
        order = torch.argsort(scores_cpu, descending=True)[:args.max_record_masks]
        kept = masks[order]
        if torch.is_floating_point(kept):
            kept_np = kept.to(torch.float32).numpy()
        else:
            kept_np = kept.numpy()

        save_dict[f"{part}__masks"] = (kept_np > 0).astype(np.uint8)
        save_dict[f"{part}__boxes"] = boxes_np[order.numpy()]
        save_dict[f"{part}__scores"] = scores_cpu[order].numpy()
        save_dict[f"{part}__indices"] = order.numpy().astype(np.int32)
        save_dict[f"{part}__all_scores"] = scores_cpu.numpy()

        meta["parts"][part] = {
            "prompt": prompt,
            "num_detections": int(scores_cpu.numel()),
            "num_stored_masks": int(len(order)),
            "scores": [float(value) for value in scores_cpu[order]],
            "max_score": float(scores_cpu.max()),
        }

    save_dict["__meta__"] = np.array(json.dumps(meta), dtype=object)
    np.savez_compressed(args.output, **save_dict)


if __name__ == "__main__":
    main()
