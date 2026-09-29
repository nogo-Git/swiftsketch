import os
import sys
from pathlib import Path

from element_candidates import (
    annotate_parts,
    resolve_candidate_parts,
)

from element_targets import (
    load_noun_phrase_rules,
    resolve_targets,
)

from semantic_part_enumerator import (
    DEFAULT_QWEN25_VL_MODEL,
    SemanticComponent,
    SemanticPartEnumeration,
    _build_prompt,
    _renormalize,
    enumerate_semantic_parts,
)
from semantic_reference_cache import ReferenceCache, compute_cache_hash


def prepare_auto_semantic_data(args, image, foreground_mask, device):
    model_id = getattr(args, "semantic_vlm_model", DEFAULT_QWEN25_VL_MODEL)
    max_parts = int(getattr(args, "max_parts", 8))
    seed = int(getattr(args, "vlm_seed", 0))
    temperature = float(getattr(args, "vlm_temperature", 0.3))
    use_caption = bool(getattr(args, "use_caption", False))
    class_name = getattr(args, "object_name", "")
    candidate_mode = getattr(args, "element_candidates", "none")
    candidate_filter = getattr(args, "candidate_filter", "visible")
    candidate_parts = resolve_candidate_parts(
        candidate_mode,
        candidate_filter,
        class_name,
        args.target,
        commonsketch_elements_path=getattr(
            args, "commonsketch_elements_path", None
        ),
        reference_visibility_root=getattr(
            args, "reference_visibility_root", None
        ),
    )
    element_source = getattr(args, "element_source", "vlm_filtered")
    weight_source = getattr(args, "weight_source", "vlm")
    condition = {
        "element_candidates": candidate_mode,
        "candidate_filter": candidate_filter,
        "use_caption": use_caption,
        "element_source": element_source,
        "weight_source": weight_source,
    }
    prompt = _build_prompt(
        class_name,
        getattr(args, "caption", ""),
        max_parts,
        use_caption=use_caption,
        candidate_parts=candidate_parts,
    )
    # The enumeration prompt does not mention the segmenter, so the VLM entry is
    # shared across conditions and only the masks are keyed by condition.
    cache_hash = compute_cache_hash(
        args.target,
        prompt,
        model_id,
        max_parts,
        seed,
        temperature,
    )
    cache = ReferenceCache(args.cache_dir, cache_hash)
    segmentation_key = cache.set_segmentation_key({
        "element_source": element_source,
        "weight_source": weight_source,
        "sam3_confidence_threshold": float(
            getattr(args, "sam3_confidence_threshold", 0.5)
        ),
        "semantic_min_area_ratio": float(
            getattr(args, "semantic_min_area_ratio", 0.0002)
        ),
        "semantic_max_masks_per_part": int(
            getattr(args, "semantic_max_masks_per_part", 4)
        ),
        "semantic_max_part_area_ratio": float(
            getattr(args, "semantic_max_part_area_ratio", 0.90)
        ),
        "union_area_check": bool(getattr(args, "union_area_check", True)),
        "segmenter": getattr(args, "semantic_segmenter", "sam3"),
    })
    rebuild = bool(getattr(args, "rebuild_reference", False))

    if cache.semantic_ready and not rebuild:
        payload = dict(cache.load_parts())
        payload.update(cache.load_segmentation())
        if element_source == "vlm_filtered":
            enumeration = SemanticPartEnumeration.from_cache(payload)
        else:
            # Table element ids must reach the masks unchanged; the VLM
            # clean-up in from_cache renames or drops them.
            enumeration = SemanticPartEnumeration.from_saved_components(payload)
        masks = cache.load_masks()
        info = _cache_info(payload, cache, enumeration, cache_hit=True)
        _write_run_debug(args, enumeration)
        print(
            f"[semantic_cache] hit={cache_hash} seg={segmentation_key}",
            flush=True,
        )
        return enumeration, masks, cache, info

    if cache.vlm_ready and not rebuild:
        # Reuse the enumeration so the segmentation can be recomputed for this
        # condition without loading the VLM.
        enumeration = SemanticPartEnumeration.from_cache({
            "parts": cache.load_parts().get("vlm_parts", []),
            "raw_output": cache.load_parts().get("raw_output", ""),
        })
        print(f"[semantic_cache] vlm_hit={cache_hash}", flush=True)
    else:
        enumeration = enumerate_semantic_parts(
            image=image,
            object_name=class_name,
            caption=getattr(args, "caption", ""),
            model_id=model_id,
            device=device,
            max_parts=max_parts,
            seed=seed,
            temperature=temperature,
            use_caption=use_caption,
            candidate_parts=candidate_parts,
        )
    original_components = list(enumeration.components)
    targets = None
    if element_source == "vlm_filtered":
        requested_parts = [component.name for component in original_components]
        part_queries = enumeration.part_queries
        segmenter_object_name = getattr(args, "object_name", "")
        skip_segmentation = enumeration.fallback
    else:
        targets = resolve_targets(
            class_name,
            element_source,
            qwen_components=original_components,
            rules=load_noun_phrase_rules(
                getattr(args, "noun_phrase_rules", None) or None
            ),
            weight_root=getattr(args, "element_weight_root", None) or None,
        )
        requested_parts = [target["element_id"] for target in targets]
        part_queries = {
            target["element_id"]: target["noun_phrase"] for target in targets
        }
        # The noun phrases already decide whether the class name is present.
        segmenter_object_name = ""
        skip_segmentation = False

    masks = {}
    records = {}

    if requested_parts and not skip_segmentation:
        try:
            segmenter = _make_segmenter(args, device)
            if segmenter is not None:
                masks, records = segmenter.segment_parts_detailed(
                    image=image,
                    parts=requested_parts,
                    foreground_mask=foreground_mask,
                    object_name=segmenter_object_name,
                    part_queries=part_queries,
                )
        except Exception as error:
            print(
                f"[semantic_segmenter] warning: outline-only after failure: {error}",
                file=sys.stderr,
                flush=True,
            )
            masks = {}
            records = {}

    retained = [
        name for name in requested_parts
        if name in masks and _mask_has_foreground(masks[name])
    ]
    dropped = [name for name in requested_parts if name not in retained]
    masks = {name: masks[name] for name in retained}
    if targets is None:
        enumeration = enumeration.filtered(retained)
    else:
        enumeration = _enumeration_from_targets(
            targets, retained, weight_source, original_components
        )
    if dropped:
        print(
            f"[semantic_segmenter] dropped parts: {','.join(dropped)}",
            flush=True,
        )
    element_records = _element_metadata(
        targets, original_components, requested_parts, part_queries,
        records, retained, class_name,
    )
    annotated_vlm_parts = annotate_parts(
        [component.public_dict() for component in original_components],
        candidate_parts, class_name,
    )
    annotated_retained_parts = annotate_parts(
        [component.public_dict() for component in enumeration.components],
        candidate_parts, class_name,
    )

    payload = {
        "schema_version": 3,
        "image_id": Path(args.target).stem,
        "class": class_name,
        "condition": condition,
        "candidates_offered": list(candidate_parts or []),
        "raw_output": enumeration.raw_text,
        "vlm_parts": annotated_vlm_parts,
        "parts": annotated_retained_parts,
        "sam_dropped_parts": dropped,
        "element_source": element_source,
        "weight_source": weight_source,
        "elements": element_records,
        "vlm_fallback": bool(enumeration.fallback),
        "parse_failed": bool(enumeration.parse_failed),
        "attempts": int(enumeration.attempts),
        "model_id": model_id,
        "max_parts": max_parts,
        "vlm_seed": seed,
        "vlm_temperature": temperature,
        "use_caption": use_caption,
    }
    if cache.segmentation_path is None:
        cache.save_parts(payload)
    else:
        if not cache.vlm_ready:
            cache.save_parts({
                key: payload[key] for key in payload
                if key not in ("parts", "sam_dropped_parts", "elements")
            })
        cache.save_segmentation({
            key: payload[key] for key in
            ("parts", "sam_dropped_parts", "elements", "element_source",
             "weight_source", "condition")
            if key in payload
        })
    cache.save_masks(masks)
    info = _cache_info(payload, cache, enumeration, cache_hit=False)
    _write_run_debug(args, enumeration)
    print(
        f"[semantic_cache] wrote={cache_hash} seg={segmentation_key}",
        flush=True,
    )
    return enumeration, masks, cache, info


def _enumeration_from_targets(targets, retained, weight_source, qwen_components):
    """Rebuild the enumeration from the retained targets and the chosen weights."""
    qwen_weights = {
        component.name: float(component.weight) for component in qwen_components
    }
    kept = [target for target in targets if target["element_id"] in set(retained)]
    components = []
    for target in kept:
        if weight_source == "table":
            weight = float(target["weight"])
        else:
            weight = qwen_weights.get(target["element_id"], 0.0)
        components.append(SemanticComponent(
            name=target["element_id"],
            phrase=target["noun_phrase"],
            count=1,
            weight=weight,
        ))
    if components and all(component.weight <= 0 for component in components):
        # Nothing to rank by; fall back to an even split rather than dropping all.
        for component in components:
            component.weight = 1.0
    # Table weights are on a 0-100 scale. Downstream expects the element weights
    # to sum to one, because the outline layer enters w(p) at weight 1.0.
    return SemanticPartEnumeration.from_components(_renormalize(components))


def _element_metadata(
    targets, qwen_components, requested_parts, part_queries, records, retained,
    class_name,
):
    """One row per element sent to the segmenter, present or not."""
    retained = set(retained)
    by_id = {target["element_id"]: target for target in (targets or [])}
    qwen_names = {component.name for component in qwen_components}
    rows = []
    for name in requested_parts:
        target = by_id.get(name)
        record = records.get(name, {})
        source = target["source"] if target else "qwen"
        rows.append({
            "element_id": name,
            "source": source,
            "noun_phrase": part_queries.get(name, name),
            "category": target["category"] if target else None,
            "weight": target["weight"] if target else None,
            "thin": bool(target["thin"]) if target else None,
            "in_qwen_enumeration": name in qwen_names,
            "sam3_present": bool(record.get("sam3_present", name in retained)),
            "sam3_detected": bool(record.get("sam3_detected", name in retained)),
            "sam3_score": float(record.get("sam3_score", 0.0)),
            "n_detections": int(record.get("n_detections", 0)),
            "n_instances": int(record.get("n_instances", 0)),
            "mask_area": int(record.get("mask_area", 0)),
            "fg_area": int(record.get("fg_area", 0)),
            "area_ratio": float(record.get("area_ratio", 0.0)),
            "instance_area_ratios": list(record.get("instance_area_ratios", [])),
            "rejected": list(record.get("rejected", [])),
            "retained": name in retained,
        })
    return rows


def _make_segmenter(args, device):
    import semantic_segmenter

    name = getattr(args, "semantic_segmenter", "sam3")
    if name == "none":
        return None
    debug_dir = os.path.join(args.output_dir, "semantic_debug")
    if name == "sam3":
        sam3_python = getattr(args, "sam3_python", "")
        if not sam3_python:
            raise ValueError("--sam3_python must point to the sam3 environment")
        return semantic_segmenter.SAM3SubprocessSegmenter(
            sam3_python=sam3_python,
            checkpoint_path=getattr(args, "sam3_checkpoint_path", ""),
            confidence_threshold=getattr(args, "sam3_confidence_threshold", 0.5),
            min_area_ratio=getattr(args, "semantic_min_area_ratio", 0.0002),
            max_masks_per_part=getattr(args, "semantic_max_masks_per_part", 4),
            debug_dir=debug_dir,
            max_part_area_ratio=getattr(args, "semantic_max_part_area_ratio", 0.90),
            record_threshold=getattr(args, "sam3_record_threshold", None),
            max_record_masks=getattr(args, "sam3_max_record_masks", 8),
            union_area_check=bool(getattr(args, "union_area_check", True)),
        )
    if name == "grounded_sam":
        return semantic_segmenter.GroundedSAMSegmenter(
            device=device,
            grounding_model_id=getattr(args, "grounding_dino_model"),
            sam_model_id=getattr(args, "sam_model"),
            box_threshold=getattr(args, "grounding_box_threshold", 0.25),
            text_threshold=getattr(args, "grounding_text_threshold", 0.20),
            min_area_ratio=getattr(args, "semantic_min_area_ratio", 0.0002),
            max_masks_per_part=getattr(args, "semantic_max_masks_per_part", 4),
            debug_dir=debug_dir,
            max_box_object_area_ratio=getattr(
                args, "grounding_max_box_object_area_ratio", 0.90
            ),
            max_part_area_ratio=getattr(args, "semantic_max_part_area_ratio", 0.90),
            prefer_small_boxes=bool(getattr(args, "grounding_prefer_small_boxes", 1)),
        )
    raise ValueError(f"Unknown semantic segmenter: {name}")


def _metadata_parts(items):
    parts = [dict(item) for item in items]
    for part in parts:
        part.setdefault("from_candidate", False)
        part.setdefault("matched_candidate", None)
    return parts


def _cache_info(payload, cache, enumeration, cache_hit):
    raw_parts = _metadata_parts(payload.get("vlm_parts", payload.get("parts", [])))
    retained_parts = _metadata_parts(payload.get("parts", []))
    candidates = list(payload.get("candidates_offered", []))
    condition = dict(payload.get("condition", {}))
    return {
        "vlm_model": payload.get("model_id", DEFAULT_QWEN25_VL_MODEL),
        "image_id": payload.get("image_id", ""),
        "class": payload.get("class", ""),
        "condition": condition,
        "candidates_offered": candidates,
        "sam_retained_parts": retained_parts,
        "max_parts": int(payload.get("max_parts", 8)),
        "vlm_seed": int(payload.get("vlm_seed", 0)),
        "vlm_temperature": float(payload.get("vlm_temperature", 0.3)),
        "use_caption": bool(payload.get("use_caption", False)),
        "n_parts_returned": len(
            payload.get("vlm_parts", payload.get("parts", []))
        ),
        "cache_hash": cache.cache_hash,
        # Surfaced at the top level so the analysis scripts need not reach into
        # the condition dict; a twelve-hour run is expensive to repeat.
        "segmentation_key": cache.segmentation_key,
        "element_source": condition.get("element_source", "vlm_filtered"),
        "weight_source": condition.get("weight_source", "vlm"),
        "parts": raw_parts,
        "sam_dropped_parts": list(payload.get("sam_dropped_parts", [])),
        "vlm_fallback": bool(payload.get("vlm_fallback", False)),
        "cache_hit": bool(cache_hit),
    }


def _write_run_debug(args, enumeration):
    debug_dir = Path(args.output_dir) / "semantic_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    (debug_dir / "vlm_raw_output.txt").write_text(
        enumeration.raw_text,
        encoding="utf-8",
    )


def _mask_has_foreground(mask):
    try:
        import torch
        if isinstance(mask, torch.Tensor):
            return bool(torch.any(mask > 0).item())
    except ImportError:
        pass
    import numpy as np
    return bool(np.any(np.asarray(mask) > 0))
