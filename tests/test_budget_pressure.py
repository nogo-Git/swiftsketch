"""The static allocated_weight_fraction measurement behind the beta decision."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_weight_table import WEIGHT_TOTAL, is_thin, load_weight_table  # noqa: E402
from measure_budget_pressure import (  # noqa: E402
    DEFAULT_CLASSES,
    DEFAULT_INSTANCES,
    element_budget,
    load_class,
    measure,
)


class ElementBudgetTests(unittest.TestCase):
    def test_beta_sets_the_element_share(self):
        self.assertEqual(element_budget(16, 0.5), 8)
        self.assertEqual(element_budget(16, 0.35), 10)
        self.assertEqual(element_budget(16, 0.2), 13)
        self.assertEqual(element_budget(32, 0.0), 32)


class MeasureTests(unittest.TestCase):
    ELEMENTS = [
        {"element": "body", "weight": 50, "instances": 1, "thin": False},
        {"element": "ears", "weight": 30, "instances": 2, "thin": False},
        {"element": "legs", "weight": 15, "instances": 4, "thin": False},
        {"element": "fur", "weight": 5, "instances": 1, "thin": True},
    ]

    def test_the_fraction_is_the_weight_of_the_elements_that_got_a_stroke(self):
        result = measure(self.ELEMENTS, 16, 0.5, "none")
        self.assertEqual(result["budget"], 8)
        self.assertEqual(
            result["allocated_weight_fraction"],
            result["allocated_weight"] / WEIGHT_TOTAL,
        )
        self.assertEqual(
            result["n_allocated"] + len(result["unallocated_elements"].split("|"))
            if result["unallocated_elements"] else result["n_allocated"],
            len(self.ELEMENTS),
        )

    def test_a_tiny_budget_leaves_the_light_elements_unallocated(self):
        result = measure(self.ELEMENTS, 4, 0.5, "none")
        self.assertEqual(result["budget"], 2)
        self.assertLess(result["allocated_weight_fraction"], 1.0)
        self.assertIn("fur", result["unallocated_elements"])

    def test_a_generous_budget_reaches_every_element(self):
        result = measure(self.ELEMENTS, 64, 0.0, "none")
        self.assertEqual(result["allocated_weight_fraction"], 1.0)
        self.assertEqual(result["unallocated_elements"], "")

    def test_the_reachable_ceiling_excludes_thin_elements(self):
        result = measure(self.ELEMENTS, 64, 0.0, "none")
        self.assertEqual(result["reachable_weight_fraction"], 0.95)

    def test_no_mode_ever_fails_to_allocate(self):
        for mode in ("none", "per_element", "per_instance"):
            for total_points in (16, 24, 32):
                for beta in (0.5, 0.35, 0.2):
                    with self.subTest(mode=mode, n=total_points, beta=beta):
                        result = measure(self.ELEMENTS, total_points, beta, mode)
                        self.assertGreater(result["allocated_weight_fraction"], 0)


class CommittedTableTests(unittest.TestCase):
    def test_every_table_element_has_an_instance_estimate(self):
        counts = json.loads(Path(DEFAULT_INSTANCES).read_text(encoding="utf-8"))
        self.assertTrue(counts["_meta"]["estimated"])
        for class_name in DEFAULT_CLASSES:
            with self.subTest(class_name):
                table = load_weight_table(class_name)
                self.assertEqual(set(counts[class_name]), set(table["elements"]))
                for name, value in counts[class_name].items():
                    self.assertIsInstance(value, int)
                    self.assertGreaterEqual(value, 1, name)

    def test_included_weights_sum_to_the_whole_table(self):
        """The fraction's denominator of 100 only holds if exclusions weigh 0."""
        for class_name in DEFAULT_CLASSES:
            with self.subTest(class_name):
                entries = load_weight_table(class_name)["elements"]
                included = sum(
                    entry["weight"] for entry in entries.values()
                    if entry["include"]
                )
                self.assertEqual(included, WEIGHT_TOTAL)

    def test_line_like_elements_are_flagged_thin(self):
        expected = {
            "guitar": {"strings", "frets"},
            "bicycle": {"chain", "spokes"},
            "fish": {"scales", "markings", "water_environment"},
        }
        for class_name, names in expected.items():
            with self.subTest(class_name):
                entries = load_weight_table(class_name)["elements"]
                flagged = {
                    name for name, entry in entries.items() if is_thin(name, entry)
                }
                self.assertEqual(flagged, names)

    def test_loading_a_class_caps_instances_at_the_segmenter_limit(self):
        counts = json.loads(Path(DEFAULT_INSTANCES).read_text(encoding="utf-8"))
        elements = load_class("guitar", None, counts, max_masks_per_part=4)
        by_name = {item["element"]: item for item in elements}
        # The estimate says twelve frets; SAM3 returns at most four masks.
        self.assertEqual(counts["guitar"]["frets"], 12)
        self.assertEqual(by_name["frets"]["instances"], 4)


if __name__ == "__main__":
    unittest.main()
