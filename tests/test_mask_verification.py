"""Verdicts from inspecting SAM3 masks, and how they gate the target set."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_targets import resolve_targets  # noqa: E402
from element_weight_table import (  # noqa: E402
    DEFAULT_VERIFICATION_PATH,
    EXCLUDED_STATUSES,
    is_thin,
    load_mask_verification,
    load_weight_table,
    verification_status,
)
from semantic_segmenter import SAM3SubprocessSegmenter  # noqa: E402

STATUSES = {"unreliable", "duplicate_of", "uncertain"}


class VerificationFileTests(unittest.TestCase):
    def setUp(self):
        self.verification = load_mask_verification()

    def test_every_entry_carries_a_status_and_its_evidence(self):
        self.assertTrue(self.verification)
        for name, row in self.verification.items():
            with self.subTest(name):
                self.assertIn(row["status"], STATUSES)
                self.assertEqual(row["verified_by"], "visual_inspection")
                self.assertTrue(row["images"])
                self.assertIn("reason", row)
                self.assertIn("observed", row)

    def test_a_duplicate_names_the_element_it_duplicates(self):
        duplicates = {
            name: row for name, row in self.verification.items()
            if row["status"] == "duplicate_of"
        }
        self.assertEqual(
            set(duplicates),
            {"airplane/horizontal_stabilizers", "flower/stamen"},
        )
        for name, row in duplicates.items():
            class_name = name.split("/")[0]
            target = row["target"]
            self.assertIn(target, load_weight_table(class_name)["elements"])

    def test_the_recorded_weights_match_the_class_tables(self):
        for name, row in self.verification.items():
            class_name, element_id = name.split("/")
            entry = load_weight_table(class_name)["elements"][element_id]
            self.assertEqual(row["weight"], entry["weight"], name)

    def test_status_lookup_returns_none_for_an_uninspected_element(self):
        self.assertIsNone(
            verification_status("rabbit", "ears", self.verification)
        )
        self.assertEqual(
            verification_status("house", "walls", self.verification),
            "unreliable",
        )


class TargetFilteringTests(unittest.TestCase):
    def test_unreliable_elements_are_not_sent(self):
        for class_name, element_id in (
            ("house", "walls"), ("guitar", "pickguard"),
        ):
            with self.subTest(class_name, element=element_id):
                ids = [
                    t["element_id"] for t in resolve_targets(class_name, "all")
                ]
                self.assertNotIn(element_id, ids)

    def test_duplicate_of_elements_are_sent_to_the_iou_rule(self):
        """The per-image mask IoU rule now decides duplicates."""
        for class_name, element_id in (
            ("flower", "stamen"), ("airplane", "horizontal_stabilizers"),
        ):
            with self.subTest(class_name, element=element_id):
                ids = [
                    t["element_id"] for t in resolve_targets(class_name, "all")
                ]
                self.assertIn(element_id, ids)

    def test_an_uncertain_element_is_still_sent(self):
        ids = [t["element_id"] for t in resolve_targets("elephant", "all")]
        self.assertIn("belly", ids)

    def test_passing_an_empty_verification_sends_everything(self):
        ids = [
            t["element_id"]
            for t in resolve_targets("house", "all", verification={})
        ]
        self.assertIn("walls", ids)

    def test_the_excluded_statuses_are_declared(self):
        self.assertEqual(set(EXCLUDED_STATUSES), {"unreliable"})


class ThinDefinitionTests(unittest.TestCase):
    def test_thin_still_marks_the_elements_a_sparse_drawing_skips(self):
        for class_name, element_id in (
            ("guitar", "strings"), ("bicycle", "spokes"),
            ("rabbit", "whiskers"), ("elephant", "wrinkles"),
        ):
            with self.subTest(class_name, element=element_id):
                entry = load_weight_table(class_name)["elements"][element_id]
                self.assertTrue(is_thin(element_id, entry))

    def test_the_docstring_no_longer_claims_masks_cannot_be_returned(self):
        doc = " ".join(is_thin.__doc__.split())
        self.assertIn("not elements a segmenter cannot find", doc)
        self.assertIn("design decision about what to draw", doc)


class UnionAreaCheckTests(unittest.TestCase):
    """Several masks under the per-mask cap can still union into the object."""

    def _segmenter(self, union_area_check):
        return SAM3SubprocessSegmenter(
            sam3_python="unused", max_part_area_ratio=0.90,
            union_area_check=union_area_check,
        )

    def _merge(self, segmenter, halves):
        fg_area = 100
        merged = np.zeros((10, 10), dtype=np.uint8)
        for mask in halves:
            merged = np.logical_or(merged, mask).astype(np.uint8)
        ratio = int(merged.sum()) / fg_area
        return ratio > segmenter.max_part_area_ratio and segmenter.union_area_check

    def test_the_flag_defaults_to_on(self):
        self.assertTrue(self._segmenter(True).union_area_check)
        self.assertTrue(SAM3SubprocessSegmenter(sam3_python="x").union_area_check)

    def test_two_accepted_halves_union_above_the_cap(self):
        left = np.zeros((10, 10), dtype=np.uint8)
        left[:, :5] = 1
        right = np.zeros((10, 10), dtype=np.uint8)
        right[:, 5:] = 1
        # Each half is 0.50 of the foreground, under the 0.90 cap; the union is 1.0.
        self.assertTrue(self._merge(self._segmenter(True), [left, right]))
        self.assertFalse(self._merge(self._segmenter(False), [left, right]))


if __name__ == "__main__":
    unittest.main()
