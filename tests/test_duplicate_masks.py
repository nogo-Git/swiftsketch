"""The per-image duplicate rule: masks with IoU >= 0.9 keep one element.

Replaces the hand-written duplicate_of verdicts. The lower SAM3 score is
removed, its weight is discarded, and the removal is recorded for meta.json.
"""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import semantic_pipeline  # noqa: E402
from element_weight_table import load_weight_table  # noqa: E402
from semantic_part_enumerator import (  # noqa: E402
    SemanticComponent, SemanticPartEnumeration,
)
from test_element_source_pipeline import Args  # noqa: E402

SIZE = 64


def _box(top, left, height=10, width=10):
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[top:top + height, left:left + width] = 1
    return mask


class RemoveDuplicateMasksTests(unittest.TestCase):
    def test_the_lower_score_of_a_coinciding_pair_is_removed(self):
        masks = {"seat": _box(10, 10), "saddle": _box(10, 10), "frame": _box(30, 30)}
        kept, removed = semantic_pipeline.remove_duplicate_masks(
            ["seat", "saddle", "frame"], masks,
            {"seat": 0.93, "saddle": 0.89, "frame": 0.5},
        )
        self.assertEqual(kept, ["seat", "frame"])
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["removed"], "saddle")
        self.assertEqual(removed[0]["kept"], "seat")
        self.assertAlmostEqual(removed[0]["iou"], 1.0)

    def test_the_score_decides_not_the_table_order(self):
        masks = {"center": _box(10, 10), "stamen": _box(10, 10)}
        kept, removed = semantic_pipeline.remove_duplicate_masks(
            ["center", "stamen"], masks, {"center": 0.6, "stamen": 0.8},
        )
        self.assertEqual(kept, ["stamen"])
        self.assertEqual(removed[0]["removed"], "center")

    def test_an_overlap_below_the_threshold_is_kept(self):
        # 10x10 against 10x12 sharing 100 px: IoU 100/120 = 0.83.
        masks = {"neck": _box(10, 10), "fretboard": _box(10, 10, width=12)}
        kept, removed = semantic_pipeline.remove_duplicate_masks(
            ["neck", "fretboard"], masks, {"neck": 0.9, "fretboard": 0.8},
        )
        self.assertEqual(kept, ["neck", "fretboard"])
        self.assertEqual(removed, [])

    def test_a_group_keeps_only_the_best_element(self):
        masks = {name: _box(10, 10) for name in ("tail", "fin", "stabilizer")}
        kept, removed = semantic_pipeline.remove_duplicate_masks(
            ["tail", "fin", "stabilizer"], masks,
            {"tail": 0.7, "fin": 0.9, "stabilizer": 0.8},
        )
        self.assertEqual(kept, ["fin"])
        self.assertEqual({row["kept"] for row in removed}, {"fin"})

    def test_a_threshold_of_zero_disables_the_rule(self):
        masks = {"seat": _box(10, 10), "saddle": _box(10, 10)}
        kept, removed = semantic_pipeline.remove_duplicate_masks(
            ["seat", "saddle"], masks, {"seat": 0.9, "saddle": 0.8}, threshold=0,
        )
        self.assertEqual(kept, ["seat", "saddle"])
        self.assertEqual(removed, [])


class PipelineDuplicateTests(unittest.TestCase):
    """seat and saddle coincide in every bicycle image; saddle must go."""

    ENUMERATION = SemanticPartEnumeration.from_components(
        [SemanticComponent("wheels", "bicycle wheels", 2, 1.0)], raw_text="{}",
    )

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.image_path = Path(self.temp_dir) / "bicycle_1.png"
        Image.new("RGB", (SIZE, SIZE), "white").save(self.image_path)
        self.calls = []

    def _segment(self, image, parts, foreground_mask, object_name, part_queries):
        self.calls.append(list(parts))
        masks, records = {}, {}
        order = list(load_weight_table("bicycle")["elements"])
        for part in parts:
            if part in ("seat", "saddle"):
                masks[part] = _box(5, 5)
            else:
                # A fixed cell per element, so a later call cannot collide.
                row, col = divmod((order.index(part) + 1) % 16, 4)
                masks[part] = _box(2 + 15 * row, 2 + 15 * col, 8, 8)
            score = {"seat": 0.93, "saddle": 0.89}.get(part, 0.5)
            records[part] = {"sam3_present": True, "sam3_score": score}
        return masks, records

    def _prepare(self, **overrides):
        options = dict(
            object_name="bicycle", element_source="all", weight_source="table",
            sam3_confidence_threshold=0.3, union_area_check=True,
        )
        options.update(overrides)
        args = Args(self.temp_dir, self.image_path, **options)
        segmenter = mock.Mock()
        segmenter.segment_parts_detailed.side_effect = self._segment
        with mock.patch.object(
            semantic_pipeline, "enumerate_semantic_parts",
            return_value=self.ENUMERATION,
        ), mock.patch.object(
            semantic_pipeline, "_make_segmenter", return_value=segmenter,
        ):
            return semantic_pipeline.prepare_auto_semantic_data(
                args=args, image=Image.new("RGB", (SIZE, SIZE), "white"),
                foreground_mask=np.ones((SIZE, SIZE), dtype=np.uint8),
                device="cpu",
            )

    def test_the_duplicate_is_removed_and_the_weights_renormalised(self):
        enumeration, masks, _, info = self._prepare()
        names = [component.name for component in enumeration.components]
        self.assertIn("seat", names)
        self.assertNotIn("saddle", names)
        self.assertNotIn("saddle", masks)
        table = load_weight_table("bicycle")["elements"]
        total = sum(table[name]["weight"] for name in names)
        for component in enumeration.components:
            self.assertAlmostEqual(
                component.weight, table[component.name]["weight"] / total, places=6
            )
        self.assertEqual(
            [(row["removed"], row["kept"]) for row in info["duplicates_removed"]],
            [("saddle", "seat")],
        )
        self.assertAlmostEqual(info["duplicates_removed"][0]["iou"], 1.0)
        self.assertEqual(info["duplicate_mask_iou"], 0.9)

    def test_a_cache_hit_repeats_the_removal_without_segmenting(self):
        first, first_masks, cache, _ = self._prepare()
        second, second_masks, _, info = self._prepare()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(info["cache_hit"])
        self.assertEqual(second.weights_text, first.weights_text)
        self.assertEqual(set(second_masks), set(first_masks))
        # The cache keeps both masks; the rule is re-derived on each run.
        self.assertIn("saddle", cache.load_masks())

    def test_only_elements_missing_from_the_cache_are_segmented(self):
        _, _, cache, _ = self._prepare()
        payload = cache.load_segmentation()
        payload["elements"] = [
            row for row in payload["elements"] if row["element_id"] != "fork"
        ]
        cache.save_segmentation(payload)
        stored = {name: mask.copy() for name, mask in cache.load_masks().items()
                  if name != "fork"}
        self._prepare()
        self.assertEqual(self.calls[-1], ["fork"])
        reloaded = cache.load_masks()
        for name, mask in stored.items():
            np.testing.assert_array_equal(reloaded[name], mask)

    def test_the_threshold_can_turn_the_rule_off(self):
        enumeration, _, _, info = self._prepare(duplicate_mask_iou=0.0)
        names = [component.name for component in enumeration.components]
        self.assertIn("saddle", names)
        self.assertEqual(info["duplicates_removed"], [])


if __name__ == "__main__":
    unittest.main()
