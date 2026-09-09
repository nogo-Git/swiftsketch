"""The static element_source x instance_floor prediction."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "ControlSketch"))

from measure_budget_pressure import load_class, measure  # noqa: E402
from predict_conditions import (  # noqa: E402
    CONDITIONS,
    DEFAULT_CACHE,
    class_elements,
    load_enumerations,
    measure_set,
)

ELEMENTS = [
    {"element": "body", "weight": 60, "thin": False},
    {"element": "ears", "weight": 30, "thin": False},
    {"element": "fur", "weight": 10, "thin": True},
]
ALL = {item["element"] for item in ELEMENTS}


class MeasureSetTests(unittest.TestCase):
    def test_a_subset_is_scored_against_the_whole_class(self):
        result = measure_set(ELEMENTS, {"body"}, 32, 0.5, "none", 0.05)
        self.assertEqual(result["set_weight_fraction"], 0.60)
        self.assertEqual(result["allocated_weight_fraction"], 0.60)
        # The denominator stays the class ceiling, so a subset cannot reach 1.
        self.assertAlmostEqual(result["allocated_of_reachable"], 60 / 90)

    def test_the_full_set_can_reach_the_ceiling(self):
        result = measure_set(ELEMENTS, ALL, 32, 0.5, "none", 0.05)
        self.assertEqual(result["set_weight_fraction"], 1.0)
        self.assertEqual(result["allocated_of_reachable"], 1.0)

    def test_an_empty_set_scores_zero_without_raising(self):
        result = measure_set(ELEMENTS, set(), 32, 0.5, "none", 0.05)
        self.assertEqual(result["allocated_weight_fraction"], 0.0)
        self.assertEqual(result["n_allocated"], 0)

    def test_unallocated_elements_are_listed(self):
        result = measure_set(ELEMENTS, ALL, 4, 0.5, "none", 0.05)
        self.assertEqual(result["budget"], 2)
        self.assertIn("fur", result["unallocated_elements"])


class ConditionNamingTests(unittest.TestCase):
    def test_the_four_cells_are_named_as_in_the_experiment_table(self):
        self.assertEqual(CONDITIONS[("vlm_kept", "per_element")], "D0")
        self.assertEqual(CONDITIONS[("vlm_kept", "none")], "D0a")
        self.assertEqual(CONDITIONS[("all", "per_element")], "D0b")
        self.assertEqual(CONDITIONS[("all", "none")], "D1")


class AgreementWithBudgetPressureTests(unittest.TestCase):
    """The all-element cells must reproduce the budget-pressure numbers."""

    def test_the_all_cell_matches_the_class_level_measurement(self):
        counts = json.loads(
            (ROOT / "configs/element_instances.json").read_text(encoding="utf-8")
        )
        for class_name in ("rabbit", "guitar", "horse"):
            elements = class_elements(class_name)
            every = {item["element"] for item in elements}
            reference = load_class(class_name, None, counts, 4)
            for total_points in (16, 24, 32):
                for floor in ("per_element", "none"):
                    with self.subTest(class_name, n=total_points, floor=floor):
                        predicted = measure_set(
                            elements, every, total_points, 0.5, floor, 0.05
                        )
                        measured = measure(
                            reference, total_points, 0.5, floor, 0.05
                        )
                        self.assertAlmostEqual(
                            predicted["allocated_weight_fraction"],
                            measured["allocated_weight_fraction"],
                        )


class CachedEnumerationTests(unittest.TestCase):
    def test_the_baseline_enumerations_cover_every_class(self):
        if not Path(DEFAULT_CACHE).is_dir():
            self.skipTest("baseline run cache is not available on this host")
        enumerations, _ = load_enumerations(DEFAULT_CACHE)
        classes = {class_name for class_name, _ in enumerations}
        self.assertEqual(len(enumerations), 50)
        self.assertEqual(len(classes), 10)
        for sets in enumerations.values():
            # SAM3 only ever removes elements from what the VLM listed.
            self.assertTrue(sets["vlm_kept"] <= sets["vlm_raw"])


if __name__ == "__main__":
    unittest.main()
