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

    # The table sources rebuild their elements from the cached masks on every
    # run (below), so the duplicate removal and a changed target set are
    # applied to a cache hit as well. Only the VLM source returns early.
    if (
        element_source == "vlm_filtered"
        and cache.semantic_ready and not rebuild
    ):
        payload = dict(cache.load_parts())
        payload.update(cache.load_segmentation())
        enumeration = SemanticPartEnumeration.from_cache(payload)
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
    cached_rows = {}
    if targets is not None and cache.segmentation_ready and not rebuild:
        # Masks are cached per element, and SAM3 segments each prompt on its
        # own, so only elements the cache has never seen go to the segmenter.
        # The masks already cached stay byte-identical.
        masks = cache.load_masks()
        cached_rows = {
            row["element_id"]: row
            for row in cache.load_segmentation().get("elements", [])
        }
    to_segment = [name for name in requested_parts if name not in cached_rows]
    segmentation_failed = False

    if to_segment and not skip_segmentation:
        try:
            segmenter = _make_segmenter(args, device)
            if segmenter is not None:
                new_masks, records = segmenter.segment_parts_detailed(
                    image=image,
                    parts=to_segment,
                    foreground_mask=foreground_mask,
                    object_name=segmenter_object_name,
                    part_queries=part_queries,
                )
                masks.update(new_masks)
        except Exception as error:
            print(
                f"[semantic_segmenter] warning: outline-only after failure: {error}",
                file=sys.stderr,
                flush=True,
            )
            masks = {}
            records = {}
            cached_rows = {}
            to_segment = list(requested_parts)
            # Never overwrite a good cache entry with the empty fallback.
            segmentation_failed = True

    present = [
        name for name in requested_parts
        if name in masks and _mask_has_foreground(masks[name])
    ]
    duplicates = []
    retained = present
    if targets is not None:
        scores = {
            name: float(
                records.get(name, cached_rows.get(name, {})).get("sam3_score", 0.0)
            )
            for name in present
        }
        retained, duplicates = remove_duplicate_masks(
            present, masks, scores,
            float(getattr(args, "duplicate_mask_iou", DEFAULT_DUPLICATE_IOU)),
        )
    dropped = [name for name in requested_parts if name not in present]
    # The cache keeps every present mask; the duplicate removal is re-derived
    # from them on each run.
    masks = {name: masks[name] for name in present}
    if targets is None:
        enumeration = enumeration.filtered(retained)
    else:
        enumeration = _enumeration_from_targets(
            targets, retained, weight_source, original_components,
            weight_overrides=apply_duplicate_weights(
                duplicates,
                _raw_weights(targets, weight_source, original_components),
            ),
        )
    if dropped:
        print(
            f"[semantic_segmenter] dropped parts: {','.join(dropped)}",
            flush=True,
        )
    for pair in duplicates:
        print(
            f"[semantic_segmenter] duplicate: dropped {pair['removed']} "
            f"(score {pair['removed_score']:.3f}) for {pair['kept']} "
            f"(score {pair['kept_score']:.3f}), IoU {pair['iou']:.3f}, "
            f"weight {pair['applied_weight']:g}",
            flush=True,
        )
    new_rows = _element_metadata(
        targets, original_components, to_segment, part_queries,
        records, present, class_name,
    )
    element_records = [
        cached_rows[name] if name in cached_rows
        else next(row for row in new_rows if row["element_id"] == name)
        for name in requested_parts
    ]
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
        "duplicates_removed": duplicates,
    }
    cache_hit = targets is not None and not to_segment
    if not cache_hit and not segmentation_failed:
        if cache.segmentation_path is None:
            cache.save_parts(payload)
        else:
            if not cache.vlm_ready:
                cache.save_parts({
                    key: payload[key] for key in payload
                    if key not in ("parts", "sam_dropped_parts", "elements",
                                   "duplicates_removed")
                })
            cache.save_segmentation({
                key: payload[key] for key in
                ("parts", "sam_dropped_parts", "elements", "element_source",
                 "weight_source", "condition", "duplicates_removed")
                if key in payload
            })
        cache.save_masks(masks)
    info = _cache_info(payload, cache, enumeration, cache_hit=cache_hit)
    info["duplicates_removed"] = duplicates
    info["duplicate_mask_iou"] = (
        float(getattr(args, "duplicate_mask_iou", DEFAULT_DUPLICATE_IOU))
        if targets is not None else None
    )
    _write_run_debug(args, enumeration)
    print(
        f"[semantic_cache] {'hit' if cache_hit else 'wrote'}={cache_hash} "
        f"seg={segmentation_key} segmented={len(to_segment)}",
        flush=True,
    )
    return enumeration, {name: masks[name] for name in retained}, cache, info


DEFAULT_DUPLICATE_IOU = 0.9


def _mask_iou(first, second):
    import numpy as np

    first = np.asarray(first) > 0
    second = np.asarray(second) > 0
    union = int(np.logical_or(first, second).sum())
    if union == 0:
        return 0.0
    return int(np.logical_and(first, second).sum()) / union


def remove_duplicate_masks(names, masks, scores, threshold=DEFAULT_DUPLICATE_IOU):
    """Keep one element of every group whose masks coincide.

    Elements are visited from the highest SAM3 score down (ties keep the
    target order). One whose mask has IoU >= ``threshold`` with an element
    already kept is removed, recorded against the kept element it overlaps
    most. ``threshold <= 0`` disables the rule. Returns ``(kept, removed)``;
    ``kept`` preserves the order of ``names``. The kept element's mask stands
    for the group; ``apply_duplicate_weights`` gives it the group's largest
    weight before the caller renormalises.
    """
    names = list(names)
    if threshold <= 0:
        return names, []
    arrays = {name: _mask_numpy_bool(masks[name]) for name in names}
    order = sorted(
        range(len(names)), key=lambda index: (-scores.get(names[index], 0.0), index)
    )
    kept, removed = [], []
    for index in order:
        name = names[index]
        overlaps = [(_mask_iou(arrays[name], arrays[other]), other) for other in kept]
        best_iou, best = max(overlaps, default=(0.0, None))
        if best is not None and best_iou >= threshold:
            removed.append({
                "removed": name, "kept": best, "iou": round(best_iou, 6),
                "removed_score": scores.get(name, 0.0),
                "kept_score": scores.get(best, 0.0),
            })
        else:
            kept.append(name)
    kept_set = set(kept)
    return [name for name in names if name in kept_set], removed


def _mask_numpy_bool(mask):
    import numpy as np
    try:
        import torch
        if isinstance(mask, torch.Tensor):
            return mask.detach().cpu().numpy() > 0
    except ImportError:
        pass
    return np.asarray(mask) > 0


def _raw_weights(targets, weight_source, qwen_components):
    """Unnormalised weight per target under the chosen weight source."""
    qwen_weights = {
        component.name: float(component.weight) for component in qwen_components
    }
    return {
        target["element_id"]: (
            float(target["weight"]) if weight_source == "table"
            else qwen_weights.get(target["element_id"], 0.0)
        )
        for target in targets
    }


def apply_duplicate_weights(duplicates, raw_weights):
    """Give each kept element the largest weight of its duplicate group.

    Whichever name survives, the region is the same one, so the group's weight
    must not depend on which element had the higher SAM3 score. The weights
    are not summed: listing one part twice does not make it more important.
    Returns ``{kept: applied_weight}`` and annotates ``duplicates`` in place.
    """
    groups = {}
    for pair in duplicates:
        groups.setdefault(pair["kept"], [pair["kept"]]).append(pair["removed"])
    applied = {
        kept: max(raw_weights.get(name, 0.0) for name in members)
        for kept, members in groups.items()
    }
    for pair in duplicates:
        pair["kept_weight"] = raw_weights.get(pair["kept"], 0.0)
        pair["removed_weight"] = raw_weights.get(pair["removed"], 0.0)
        pair["applied_weight"] = applied[pair["kept"]]
    return applied


def _enumeration_from_targets(
    targets, retained, weight_source, qwen_components, weight_overrides=None,
):
    """Rebuild the enumeration from the retained targets and the chosen weights."""
    raw_weights = _raw_weights(targets, weight_source, qwen_components)
    weight_overrides = weight_overrides or {}
    kept = [target for target in targets if target["element_id"] in set(retained)]
    components = []
    for target in kept:
        weight = weight_overrides.get(
            target["element_id"], raw_weights[target["element_id"]]
        )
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
