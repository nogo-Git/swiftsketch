"""element_source and weight_source as wired into prepare_auto_semantic_data."""

from pathlib import Path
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


class Args:
    def __init__(self, temp_dir, image_path, **overrides):
        self.target = str(image_path)
        self.output_dir = str(temp_dir)
        self.cache_dir = str(Path(temp_dir) / "cache")
        self.object_name = "rabbit"
        self.caption = ""
        self.element_candidates = "none"
        self.candidate_filter = "visible"
        self.use_caption = False
        self.max_parts = 8
        self.vlm_seed = 0
        self.vlm_temperature = 0.3
        self.rebuild_reference = False
        self.semantic_segmenter = "sam3"
        self.element_source = "vlm_filtered"
        self.weight_source = "vlm"
        self.element_weight_root = ""
        self.noun_phrase_rules = ""
        self.sam3_confidence_threshold = 0.5
        self.semantic_min_area_ratio = 0.0002
        self.semantic_max_masks_per_part = 4
        self.semantic_max_part_area_ratio = 0.90
        self.union_area_check = False
        for key, value in overrides.items():
            setattr(self, key, value)


class PipelineElementSourceTests(unittest.TestCase):
    ENUMERATION = SemanticPartEnumeration.from_components([
        SemanticComponent("ears", "rabbit ears", 2, 0.7),
        SemanticComponent("collar", "rabbit collar", 1, 0.3),
    ], raw_text='{"parts":[]}')

    def _run(self, **overrides):
        temp_dir = tempfile.mkdtemp()
        image_path = Path(temp_dir) / "rabbit_0.png"
        Image.new("RGB", (8, 8), "white").save(image_path)
        args = Args(temp_dir, image_path, **overrides)
        segmenter = mock.Mock()

        def segment(image, parts, foreground_mask, object_name, part_queries):
            masks, records = {}, {}
            for index, part in enumerate(parts):
                present = index % 2 == 0
                if present:
                    masks[part] = np.ones((8, 8), dtype=np.uint8)
                records[part] = {
                    "sam3_present": present,
                    "sam3_detected": present,
                    "sam3_score": 0.9 if present else 0.11,
                    "n_detections": 1 if present else 0,
                    "n_instances": 2 if present else 0,
                    "mask_area": 64 if present else 0,
                    "fg_area": 64,
                    "area_ratio": 1.0 if present else 0.0,
                    "instance_area_ratios": [],
                    "rejected": [],
                }
            self.last_call = {
                "parts": list(parts), "queries": dict(part_queries),
                "object_name": object_name,
            }
            return masks, records

        segmenter.segment_parts_detailed.side_effect = segment
        with mock.patch.object(
            semantic_pipeline, "enumerate_semantic_parts",
            return_value=self.ENUMERATION,
        ), mock.patch.object(
            semantic_pipeline, "_make_segmenter", return_value=segmenter
        ):
            enumeration, masks, cache, info = (
                semantic_pipeline.prepare_auto_semantic_data(
                    args=args, image=Image.new("RGB", (8, 8), "white"),
                    foreground_mask=np.ones((8, 8), dtype=np.uint8),
                    device="cpu",
                )
            )
        return enumeration, masks, cache, info

    def test_the_default_sends_only_what_the_model_listed(self):
        self._run()
        self.assertEqual(self.last_call["parts"], ["ears", "collar"])
        self.assertEqual(self.last_call["queries"]["ears"], "rabbit ears")
        self.assertEqual(self.last_call["object_name"], "rabbit")

    def test_all_sends_the_whole_table_plus_the_image_specific_part(self):
        self._run(element_source="all", weight_source="table")
        parts = self.last_call["parts"]
        table = load_weight_table("rabbit")
        for name, entry in table["elements"].items():
            if entry["include"]:
                self.assertIn(name, parts)
        self.assertIn("collar", parts)
        # Conventions and context never reach the segmenter.
        for name in ("whiskers", "fur", "hopping_motion", "carrot"):
            self.assertNotIn(name, parts)
        # The phrases carry the class, so the segmenter must not add it again.
        self.assertEqual(self.last_call["object_name"], "")
        self.assertEqual(self.last_call["queries"]["ears"], "rabbit ears")

    def test_commonsense_leaves_out_the_image_specific_part(self):
        self._run(element_source="commonsense", weight_source="table")
        self.assertNotIn("collar", self.last_call["parts"])
        self.assertIn("head", self.last_call["parts"])

    def test_absent_elements_keep_a_score_in_the_metadata(self):
        _, _, cache, _ = self._run(element_source="all", weight_source="table")
        payload = cache.load_segmentation()
        rows = {row["element_id"]: row for row in payload["elements"]}
        absent = [row for row in rows.values() if not row["sam3_present"]]
        self.assertTrue(absent)
        for row in absent:
            self.assertEqual(row["sam3_score"], 0.11)
            self.assertFalse(row["retained"])
        for row in rows.values():
            self.assertIn(row["source"], {"commonsense", "qwen", "both"})
            self.assertIn("n_instances", row)
            self.assertIn("area_ratio", row)
        self.assertEqual(rows["ears"]["source"], "both")
        self.assertEqual(rows["collar"]["source"], "qwen")

    def test_table_weights_replace_the_per_image_weights(self):
        enumeration, _, _, _ = self._run(
            element_source="all", weight_source="table"
        )
        table = load_weight_table("rabbit")["elements"]
        kept = [component.name for component in enumeration.components]
        expected = [table[name]["weight"] for name in kept]
        total = sum(expected)
        for component, weight in zip(enumeration.components, expected):
            self.assertAlmostEqual(component.weight, weight / total, places=6)

    def test_both_weight_sources_normalise_the_same_way(self):
        """Element weights must sum to one: the outline enters w(p) at 1.0.

        Both routes go through semantic_part_enumerator._renormalize. The VLM
        route reaches it from _normalize_components at parse time and again
        from filtered() after SAM3 drops; the table route reaches it from
        _enumeration_from_targets.
        """
        for element_source, weight_source in (
            ("vlm_filtered", "vlm"), ("all", "table"), ("all", "vlm"),
            ("commonsense", "table"),
        ):
            with self.subTest(element_source, weight_source=weight_source):
                enumeration, _, _, _ = self._run(
                    element_source=element_source, weight_source=weight_source
                )
                weights = [c.weight for c in enumeration.components]
                self.assertTrue(weights)
                self.assertAlmostEqual(sum(weights), 1.0, places=6)
                self.assertTrue(all(0.0 <= value <= 1.0 for value in weights))

    def test_the_condition_is_recorded_for_the_cache(self):
        _, _, cache, info = self._run(
            element_source="all", weight_source="table"
        )
        self.assertEqual(info["condition"]["element_source"], "all")
        self.assertEqual(info["condition"]["weight_source"], "table")
        # Also at the top level, where meta.json and the analysis scripts read.
        self.assertEqual(info["element_source"], "all")
        self.assertEqual(info["weight_source"], "table")
        self.assertEqual(info["segmentation_key"], cache.segmentation_key)

    def test_conditions_share_the_enumeration_but_not_the_masks(self):
        """The prompt never mentions the segmenter, so the VLM entry is shared."""
        _, _, default_cache, _ = self._run()
        _, _, all_cache, _ = self._run(element_source="all")
        self.assertEqual(default_cache.cache_hash, all_cache.cache_hash)
        self.assertNotEqual(
            default_cache.segmentation_key, all_cache.segmentation_key
        )
        self.assertNotEqual(default_cache.masks_path, all_cache.masks_path)

    def test_the_default_condition_keeps_the_unkeyed_mask_file(self):
        _, _, cache, _ = self._run()
        self.assertTrue(cache.legacy_segmentation)
        self.assertEqual(cache.masks_path.name, "masks.npz")
        self.assertIsNone(cache.segmentation_path)

    def test_two_presence_thresholds_do_not_share_masks(self):
        """The threshold was absent from the key, so conditions collided."""
        _, _, low, _ = self._run(
            element_source="all", weight_source="table",
            sam3_confidence_threshold=0.3,
        )
        _, _, high, _ = self._run(
            element_source="all", weight_source="table",
            sam3_confidence_threshold=0.5,
        )
        self.assertEqual(low.cache_hash, high.cache_hash)
        self.assertNotEqual(low.segmentation_key, high.segmentation_key)
        self.assertNotEqual(low.masks_path, high.masks_path)


if __name__ == "__main__":
    unittest.main()
