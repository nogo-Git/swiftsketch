"""object_sketching.py with the class table's elements only, at uniform weight ("table-uniform").

C2 (object_sketching_uniform.py) with the VLM taken out:

  elements  the class table's included elements (configs/element_weights/<class>.json,
            include: true). Qwen is never run and its cached enumeration is not read,
            so an element only Qwen named (horse: nose) is not a target. With no Qwen
            components, element_source "all" (the proposed method's argument) yields
            exactly the table loop of element_targets.resolve_targets, and the noun
            phrases come from noun_phrase_rules as before.
  weights   every target's raw weight is 1, so after the exclusion and the duplicate
            merge each of the K remaining elements gets w_k = 1/K (as in C2), for the
            stroke allocation and for the coverage weight of the geometry reference
            (outline pixels 1, element contour pixels 1/K).

Every argument is the proposed method's (run_one of run_v2_chain.sh, mode d0b). The
cache hash and the segmentation key do not depend on the Qwen output, so the masks
cached for C2 are found under the same names and SAM3 runs only for an element the
cache has never seen.

Which elements get no stroke (--zero_order, read and removed here before
object_sketching.py parses its arguments):

  table   (default) as before: semantic_init.allocate gives the one-stroke floor
          in descending weight, ties in table order, so with fewer element strokes
          than elements the last elements of the table get none.
  length  plan A: the floor goes in descending contour length instead, the length
          of the element's contour left after the part within 4 px of the outline
          is removed (the regions semantic_init.build_semantic_initial_points
          allocates over), ties in table order. Everything else is allocate's:
          the floor only exists for elements whose weight passes the threshold,
          and the strokes left after the floor go by largest remainder with ties
          in table order. Only instance_floor per_element (run_one's) changes.
  interior  plan C: as length, but the floor goes in descending ratio of the
          contour left after the outline part is removed to the contour before
          it, ties by the contour left (longer first), then table order. The
          contour before is not kept by build_semantic_initial_points, so it is
          taken again with its own function and arguments: _find_contours of
          the element mask it allocates over (part_masks_for_loss, the mask
          clipped to the foreground) with its min_perimeter, closed.

Usage: python object_sketching_table_uniform.py [--zero_order table|length] <object_sketching.py arguments>
"""

import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import semantic_init  # noqa: E402
import semantic_pipeline  # noqa: E402

QwenFreeEnumeration = semantic_pipeline.SemanticPartEnumeration


def _no_qwen_enumeration(*args, **kwargs):
    print("[table_uniform] Qwen not run: elements from the class table only", flush=True)
    return QwenFreeEnumeration.from_components([], raw_text="")


class _TableOnlyEnumeration(QwenFreeEnumeration):
    """The cached Qwen enumeration is not read either."""

    @classmethod
    def from_cache(cls, payload):
        print("[table_uniform] cached Qwen enumeration ignored", flush=True)
        return cls.from_components([], raw_text="")


def _uniform_raw_weights(targets, weight_source, qwen_components):
    return {target["element_id"]: 1.0 for target in targets}


ZERO_ORDERS = ("table", "length", "interior")
zero_order = "table"
_table_allocate_elements = semantic_init.allocate_elements


def set_zero_order(order):
    global zero_order
    if order not in ZERO_ORDERS:
        raise ValueError(f"unknown zero_order: {order}")
    zero_order = order


def contour_lengths(regions, part_masks, min_perimeter, parts):
    """(left, before) per part: the contour build_semantic_initial_points keeps
    after the outline part is removed (its regions), and the closed contour of
    the same mask before the removal (_find_contours, as it takes them)."""
    left = np.array([sum(region["perimeter"] for region in regions if region["part"] == part)
                     for part in parts], dtype=np.float64)
    before = np.array([sum(semantic_init._polyline_length(contour, closed=True)
                           for contour in semantic_init._find_contours(part_masks[part], min_perimeter))
                       for part in parts], dtype=np.float64)
    return left, before


def _caller_lengths(n_weights):
    """(left, before) contour length of each element allocate_elements is called for.

    Read from build_semantic_initial_points' own locals, so the lengths are the
    ones it allocates over (after the outline overlap and the minimum perimeter).
    """
    frame = sys._getframe(2)
    if frame.f_code is not semantic_init.build_semantic_initial_points.__code__:
        raise RuntimeError("allocate_elements called from outside build_semantic_initial_points")
    local = frame.f_locals
    parts = list(local["part_order"])
    if "semantic_indices" in local and len(local["semantic_indices"]) == n_weights:
        parts = [parts[index] for index in local["semantic_indices"]]
    if len(parts) != n_weights:
        raise RuntimeError(f"{len(parts)} parts for {n_weights} weights")
    return contour_lengths(local["regions"], local["part_masks_for_loss"], local["min_perimeter"], parts)


def floor_order(lengths, before, order):
    """Indices in the order the one-stroke floor is handed out (stable: ties in table order)."""
    index = np.arange(len(lengths))
    if order == "length":
        return sorted(index, key=lambda i: -lengths[i])
    ratio = np.divide(lengths, before, out=np.zeros_like(lengths), where=before > 0)
    return sorted(index, key=lambda i: (-ratio[i], -lengths[i]))


def _allocate_by_order(weights, n_total, rank, min_per_part, w_thresh):
    """semantic_init.allocate with the floor in the given order instead of descending weight."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.where(np.isfinite(weights) & (weights >= 0), weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()
    allocation = np.zeros(len(weights), dtype=np.int32)

    position = {index: place for place, index in enumerate(rank)}
    eligible = sorted(np.flatnonzero(weights >= w_thresh), key=lambda index: position[index])
    remaining = int(n_total)
    for index in eligible:
        if remaining < min_per_part:
            break
        allocation[index] += min_per_part
        remaining -= min_per_part

    if remaining:
        raw = weights * remaining
        extra = np.floor(raw).astype(np.int32)
        allocation += extra
        remainder = remaining - int(extra.sum())
        if remainder:
            fractions = raw - extra
            order = np.argsort(-fractions, kind="stable")
            allocation[order[:remainder]] += 1

    assert int(allocation.sum()) == n_total
    return allocation


def _allocate_elements(weights, total_points, instance_floor=semantic_init.DEFAULT_INSTANCE_FLOOR,
                       instance_counts=None, weight_threshold=semantic_init.DEFAULT_WEIGHT_THRESHOLD):
    if zero_order == "table" or instance_floor != "per_element" or len(weights) == 0:
        return _table_allocate_elements(weights, total_points, instance_floor=instance_floor,
                                        instance_counts=instance_counts, weight_threshold=weight_threshold)
    if weight_threshold < 0:
        raise ValueError("weight_threshold must be non-negative")
    lengths, before = _caller_lengths(len(weights))
    return _allocate_by_order(weights, total_points, floor_order(lengths, before, zero_order),
                              min_per_part=1, w_thresh=weight_threshold)


semantic_pipeline.enumerate_semantic_parts = _no_qwen_enumeration
semantic_pipeline.SemanticPartEnumeration = _TableOnlyEnumeration
semantic_pipeline._raw_weights = _uniform_raw_weights
semantic_init.allocate_elements = _allocate_elements

if __name__ == "__main__":
    if "--zero_order" in sys.argv:
        at = sys.argv.index("--zero_order")
        set_zero_order(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    print(f"[table_uniform] zero_order={zero_order}", flush=True)
    sys.argv[0] = str(HERE / "object_sketching.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
