import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor
import os


def _load_worker_meta(data):
    import json
    if "__meta__" not in data:
        return {}
    raw = data["__meta__"]
    try:
        return json.loads(str(raw.item() if hasattr(raw, "item") else raw))
    except (ValueError, TypeError):
        return {}


def _to_binary_mask(mask, target_size):
    if isinstance(mask, torch.Tensor):
        tensor = mask.detach().float().cpu()
        while tensor.ndim > 2:
            tensor = tensor.squeeze(0)
        if tuple(tensor.shape[-2:]) != tuple(target_size):
            tensor = F.interpolate(
                tensor[None, None],
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        arr = tensor.numpy()
    else:
        arr = np.asarray(mask, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if tuple(arr.shape[:2]) != tuple(target_size):
            arr = cv2.resize(arr, (target_size[1], target_size[0]))

    if arr.max() > 1.0:
        arr = arr / 255.0
    return (arr >= 0.5).astype(np.uint8)


class GroundedSAMSegmenter:
    def __init__(
        self,
        device,
        grounding_model_id="IDEA-Research/grounding-dino-base",
        sam_model_id="facebook/sam-vit-base",
        box_threshold=0.25,
        text_threshold=0.20,
        min_area_ratio=0.0002,
        max_masks_per_part=4,
        debug_dir=None,
        max_box_object_area_ratio=0.90,
        max_part_area_ratio=0.90,
        prefer_small_boxes=True,
    ):
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.min_area_ratio = min_area_ratio
        self.max_masks_per_part = max_masks_per_part

        self.grounding_processor = AutoProcessor.from_pretrained(grounding_model_id)
        self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            grounding_model_id
        ).to(device)
        self.grounding_model.eval()

        self.sam_processor = SamProcessor.from_pretrained(sam_model_id)
        self.sam_model = SamModel.from_pretrained(sam_model_id).to(device)
        self.sam_model.eval()
        
        self.debug_dir = debug_dir
        if self.debug_dir is not None:
            os.makedirs(self.debug_dir, exist_ok=True)
            
        self.max_box_object_area_ratio = max_box_object_area_ratio
        self.max_part_area_ratio = max_part_area_ratio
        self.prefer_small_boxes = prefer_small_boxes

    def segment_parts(self, image, parts, foreground_mask=None, object_name="", part_queries=None):
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        h, w = image.height, image.width

        if foreground_mask is not None:
            fg = _to_binary_mask(foreground_mask, (h, w))
        else:
            fg = np.ones((h, w), dtype=np.uint8)

        part_masks = {}

        for part in parts:
            boxes, scores = self._detect_boxes(image, part, object_name)

            print(
                f"[grounded_sam] part={part} raw_boxes={len(boxes)} "
                f"scores={[round(float(s), 3) for s in scores]}",
                flush=True,
            )

            self._save_grounding_boxes(image, part, boxes, scores, "raw")

            if boxes.numel() == 0:
                warnings.warn(f"Grounding DINO found no boxes for part: {part}")
                continue

            boxes, scores = self._filter_large_boxes(boxes, scores, fg, part)
            self._save_grounding_boxes(image, part, boxes, scores, "filtered")

            if boxes.numel() == 0:
                print(f"[grounded_sam] no usable boxes for part={part}", flush=True)
                continue

            boxes, scores = self._keep_top_boxes(boxes, scores, fg)
            self._save_grounding_boxes(image, part, boxes, scores, "used")
    
            masks = self._segment_boxes(image, boxes)

            fg_area = max(int(fg.sum()), 1)
            merged = np.zeros((h, w), dtype=np.uint8)
            min_area = int(h * w * self.min_area_ratio)

            for mask in masks:
                mask_np = mask.astype(np.uint8)
                mask_np = np.logical_and(mask_np > 0, fg > 0).astype(np.uint8)

                mask_area = int(mask_np.sum())
                fg_ratio = mask_area / float(fg_area)

                print(
                    f"[grounded_sam] part={part} mask_area={mask_area} fg_ratio={fg_ratio:.3f}",
                    flush=True,
                )

                if mask_area < min_area:
                    continue
                if fg_ratio > self.max_part_area_ratio:
                    print(f"[grounded_sam] skip whole-object-like mask: {part}", flush=True)
                    continue

                merged = np.logical_or(merged > 0, mask_np > 0).astype(np.uint8)

            if merged.sum() > 0:
                part_masks[part] = torch.from_numpy(merged).float()
            else:
                warnings.warn(f"SAM masks for part '{part}' were filtered out.")

        return part_masks

    def _detect_boxes(self, image, part, object_name):
        query = self._make_query(part, object_name)
        text = f"{query}."

        inputs = self.grounding_processor(
            images=image,
            text=text,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.grounding_model(**inputs)

        target_sizes = [(image.height, image.width)]

        try:
            results = self.grounding_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )
        except TypeError:
            results = self.grounding_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )

        result = results[0]
        boxes = result.get("boxes", torch.empty((0, 4))).detach().cpu()
        scores = result.get("scores", torch.empty((0,))).detach().cpu()
        return boxes, scores

    def _segment_boxes(self, image, boxes):
        input_boxes = [boxes.tolist()]

        inputs = self.sam_processor(
            images=image,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.sam_model(**inputs, multimask_output=False)

        masks = self.sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]

        # Common shapes:
        # [num_boxes, 1, H, W] or [num_boxes, H, W]
        if masks.ndim == 4:
            masks = masks[:, 0]
        elif masks.ndim == 2:
            masks = masks.unsqueeze(0)

        return [(mask > 0).numpy().astype(np.uint8) for mask in masks]

    def _foreground_bbox_area(self, fg):
        ys, xs = np.where(fg > 0)
        if len(xs) == 0:
            return fg.shape[0] * fg.shape[1]
        return max(int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)), 1)

    def _filter_large_boxes(self, boxes, scores, fg, part):
        if boxes.numel() == 0:
            return boxes, scores

        object_box_area = self._foreground_bbox_area(fg)
        box_w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        box_h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        object_area_ratio = (box_w * box_h) / float(object_box_area)

        keep = object_area_ratio <= self.max_box_object_area_ratio
        print(
            f"[grounded_sam] part={part} box_object_ratios="
            f"{[round(float(v), 3) for v in object_area_ratio]} keep={int(keep.sum())}/{len(keep)}",
            flush=True,
        )

        return boxes[keep], scores[keep]

    def _keep_top_boxes(self, boxes, scores, fg):
        if len(boxes) <= self.max_masks_per_part and not self.prefer_small_boxes:
            return boxes, scores

        object_box_area = self._foreground_bbox_area(fg)
        box_w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        box_h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        area_ratio = (box_w * box_h) / float(object_box_area)

        if self.prefer_small_boxes:
            rank_score = scores / torch.sqrt(area_ratio + 1e-6)
        else:
            rank_score = scores

        order = torch.argsort(rank_score, descending=True)
        order = order[:self.max_masks_per_part]

        return boxes[order], scores[order]

    def _make_query(self, part, object_name):
        part = part.replace("_", " ").lower().strip()
        object_name = object_name.lower().strip()

        if object_name:
            return f"{object_name} {part}"
        return part

    def _save_grounding_boxes(self, image, part, boxes, scores, suffix):
        if self.debug_dir is None:
            return

        image_np = np.array(image.convert("RGB")).copy()
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in box.tolist()]
            score = float(scores[i]) if i < len(scores) else 0.0

            cv2.rectangle(image_np, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(
                image_np,
                f"{part}:{score:.2f}",
                (x0, max(0, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        save_path = os.path.join(self.debug_dir, f"grounding_{part}_{suffix}.jpg")
        cv2.imwrite(save_path, image_np)
        print(f"[grounded_sam] saved boxes: {save_path}", flush=True)
        
    def _foreground_bbox_area(self, fg):
        ys, xs = np.where(fg > 0)
        if len(xs) == 0:
            return fg.shape[0] * fg.shape[1]
        return max(int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)), 1)

    def _filter_large_boxes(self, boxes, scores, fg, part):
        if boxes.numel() == 0:
            return boxes, scores

        object_box_area = self._foreground_bbox_area(fg)
        box_w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        box_h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        object_area_ratio = (box_w * box_h) / float(object_box_area)

        keep = object_area_ratio <= self.max_box_object_area_ratio
        print(
            f"[grounded_sam] part={part} box_object_ratios="
            f"{[round(float(v), 3) for v in object_area_ratio]} keep={int(keep.sum())}/{len(keep)}",
            flush=True,
        )
        return boxes[keep], scores[keep]

    def _keep_top_boxes(self, boxes, scores, fg):
        if len(boxes) == 0:
            return boxes, scores

        object_box_area = self._foreground_bbox_area(fg)
        box_w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        box_h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        area_ratio = (box_w * box_h) / float(object_box_area)

        if self.prefer_small_boxes:
            rank_score = scores / torch.sqrt(area_ratio + 1e-6)
        else:
            rank_score = scores

        order = torch.argsort(rank_score, descending=True)
        order = order[:self.max_masks_per_part]
        return boxes[order], scores[order]
    

class SAM3SubprocessSegmenter:
    def __init__(
        self,
        sam3_python,
        checkpoint_path="",
        confidence_threshold=0.5,
        min_area_ratio=0.0002,
        max_masks_per_part=4,
        debug_dir=None,
        max_part_area_ratio=0.90,
        record_threshold=None,
        max_record_masks=8,
        union_area_check=True,
    ):
        self.sam3_python = sam3_python
        self.checkpoint_path = checkpoint_path
        self.confidence_threshold = confidence_threshold
        self.min_area_ratio = min_area_ratio
        self.max_masks_per_part = max_masks_per_part
        self.debug_dir = debug_dir
        self.max_part_area_ratio = max_part_area_ratio
        # Detections below the presence threshold are still recorded, so a later
        # experiment can move the threshold without invoking SAM3 again.
        self.record_threshold = record_threshold
        self.max_record_masks = max(int(max_record_masks), int(max_masks_per_part))
        # max_part_area_ratio is meant to reject an element that comes back as
        # the whole object. Applied per mask it misses the case where several
        # accepted masks union into the whole object.
        self.union_area_check = bool(union_area_check)

        if self.debug_dir is not None:
            os.makedirs(self.debug_dir, exist_ok=True)

    def segment_parts(self, image, parts, foreground_mask=None, object_name="", part_queries=None):
        masks, _ = self.segment_parts_detailed(
            image, parts, foreground_mask, object_name, part_queries
        )
        return masks

    def segment_parts_detailed(
        self, image, parts, foreground_mask=None, object_name="", part_queries=None
    ):
        """Return ``(masks, records)``.

        ``records`` carries one entry per requested element whether or not a
        mask survived: the score, how many detections there were, how many
        instances came back, and which filter removed the ones that did not.
        """
        import json
        import subprocess
        import tempfile

        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        h, w = image.height, image.width

        fg = _to_binary_mask(foreground_mask, (h, w)) if foreground_mask is not None else np.ones((h, w), dtype=np.uint8)

        worker_path = os.path.join(os.path.dirname(__file__), "sam3_segment_worker.py")

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "image.png")
            parts_path = os.path.join(tmpdir, "parts.json")
            output_path = os.path.join(tmpdir, "sam3_masks.npz")

            image.save(image_path)

            payload = []
            for part in parts:
                prompt = part_queries.get(part, part) if part_queries else part
                if object_name and object_name.lower() not in prompt.lower():
                    prompt = f"{object_name} {prompt}"
                payload.append({"part": part, "prompt": prompt})

            with open(parts_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            cmd = [
                self.sam3_python,
                worker_path,
                "--image", image_path,
                "--parts_json", parts_path,
                "--output", output_path,
                "--confidence_threshold", str(self.confidence_threshold),
                "--max_record_masks", str(self.max_record_masks),
            ]
            if self.record_threshold is not None:
                cmd.extend(["--record_threshold", str(self.record_threshold)])

            if self.checkpoint_path:
                cmd.extend(["--checkpoint_path", self.checkpoint_path])

            subprocess.run(cmd, check=True)

            data = np.load(output_path, allow_pickle=True)
            meta = _load_worker_meta(data)
            part_masks = {}
            records = {}

            min_area = int(h * w * self.min_area_ratio)
            fg_area = max(int(fg.sum()), 1)

            for part in parts:
                record = {
                    "sam3_score": float(
                        meta.get("parts", {}).get(part, {}).get("max_score", 0.0)
                    ),
                    "sam3_present": False,
                    "sam3_detected": False,
                    "n_detections": 0,
                    "n_instances": 0,
                    "mask_area": 0,
                    "fg_area": fg_area,
                    "area_ratio": 0.0,
                    "instance_area_ratios": [],
                    "rejected": [],
                    "detections": [],
                }
                records[part] = record

                key = f"{part}__masks"
                if key not in data:
                    continue

                # Measure every stored detection, not only the ones the
                # presence threshold selects, so a threshold sweep can be
                # replayed later without invoking SAM3 again.
                record["detections"] = self._detection_table(
                    data, part, fg, (h, w), min_area, fg_area
                )
                selected = self._production_masks(data, part)
                record["n_detections"] = len(selected)
                record["sam3_detected"] = bool(selected)

                merged = np.zeros((h, w), dtype=np.uint8)
                kept = 0
                for mask, score in selected:
                    mask_np = _to_binary_mask(mask, (h, w))
                    mask_np = np.logical_and(mask_np > 0, fg > 0).astype(np.uint8)

                    area = int(mask_np.sum())
                    ratio = area / float(fg_area)
                    record["instance_area_ratios"].append(round(ratio, 6))
                    if area < min_area:
                        record["rejected"].append({
                            "reason": "min_area", "score": score,
                            "area": area, "area_ratio": round(ratio, 6),
                        })
                        continue
                    if ratio > self.max_part_area_ratio:
                        record["rejected"].append({
                            "reason": "max_part_area_ratio", "score": score,
                            "area": area, "area_ratio": round(ratio, 6),
                        })
                        continue

                    kept += 1
                    merged = np.logical_or(merged > 0, mask_np > 0).astype(np.uint8)

                record["n_instances"] = kept
                merged_area = int(merged.sum())
                merged_ratio = merged_area / float(fg_area)
                record["mask_area"] = merged_area
                record["area_ratio"] = round(merged_ratio, 6)
                if (
                    self.union_area_check
                    and merged_ratio > self.max_part_area_ratio
                ):
                    record["rejected"].append({
                        "reason": "max_part_area_ratio_union", "score": None,
                        "area": merged_area, "area_ratio": round(merged_ratio, 6),
                    })
                    record["n_instances"] = 0
                    continue
                if merged_area > 0:
                    part_masks[part] = torch.from_numpy(merged).float()
                    record["sam3_present"] = True

            return part_masks, records

    def _detection_table(self, data, part, fg, size, min_area, fg_area):
        """Per-detection score, query index and area after the foreground cut.

        Presence at any threshold at or above the record threshold follows from
        this table: take the detections above the threshold, keep the first
        ``max_masks_per_part`` in query order, and ask whether any of them clears
        both area filters.
        """
        masks = data[f"{part}__masks"]
        scores = data[f"{part}__scores"] if f"{part}__scores" in data else None
        indices = data[f"{part}__indices"] if f"{part}__indices" in data else None
        rows = []
        for position, mask in enumerate(masks):
            mask_np = _to_binary_mask(mask, size)
            mask_np = np.logical_and(mask_np > 0, fg > 0).astype(np.uint8)
            area = int(mask_np.sum())
            ratio = area / float(fg_area)
            rows.append({
                "index": int(indices[position]) if indices is not None else position,
                "score": float(scores[position]) if scores is not None else None,
                "area": area,
                "area_ratio": round(ratio, 6),
                "passes_min_area": area >= min_area,
                "passes_max_area_ratio": ratio <= self.max_part_area_ratio,
            })
        rows.sort(key=lambda row: row["index"])
        return rows

    def _production_masks(self, data, part):
        """Detections above the presence threshold, in the model's own order.

        The stored arrays are ranked by score so that low scores survive for
        later analysis; ``__indices`` restores the query order the historical
        selection walked, which keeps the merged mask identical.
        """
        masks = data[f"{part}__masks"]
        scores = data[f"{part}__scores"] if f"{part}__scores" in data else None
        indices = data[f"{part}__indices"] if f"{part}__indices" in data else None
        entries = []
        for position, mask in enumerate(masks):
            score = float(scores[position]) if scores is not None else None
            if score is not None and score <= self.confidence_threshold:
                continue
            order = int(indices[position]) if indices is not None else position
            entries.append((order, position, mask, score))
        entries.sort(key=lambda entry: (entry[0], entry[1]))
        return [
            (mask, score)
            for _, _, mask, score in entries[:self.max_masks_per_part]
        ]