"""The static element_source x instance_floor prediction."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_weight_table import load_weight_table  # noqa: E402
from measure_budget_pressure import load_class, measure  # noqa: E402
from predict_conditions import (  # noqa: E402
    CONDITIONS,
    DEFAULT_CACHE,
    WEIGHT_SOURCES,
    class_elements,
    load_enumerations,
    measure_set,
    report_weight_agreement,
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


class DrivingWeightTests(unittest.TestCase):
    """weight_source changes what steers the split, never the yardstick."""

    def test_the_score_still_uses_the_table_weights(self):
        driving = {"body": 0.1, "ears": 0.9}
        result = measure_set(
            ELEMENTS, {"body", "ears"}, 32, 0.5, "none", 0.05,
            driving_weights=driving,
        )
        # Both elements get a stroke, so the table weight touched is 60 + 30.
        self.assertEqual(result["allocated_weight_fraction"], 0.90)

    def test_driving_weights_can_change_which_element_is_dropped(self):
        heavy_body = measure_set(
            ELEMENTS, ALL, 2, 0.5, "none", 0.05,
            driving_weights={"body": 0.98, "ears": 0.01, "fur": 0.01},
        )
        heavy_fur = measure_set(
            ELEMENTS, ALL, 2, 0.5, "none", 0.05,
            driving_weights={"body": 0.01, "ears": 0.01, "fur": 0.98},
        )
        self.assertIn("fur", heavy_body["unallocated_elements"])
        self.assertNotIn("fur", heavy_fur["unallocated_elements"])

    def test_an_all_zero_driver_falls_back_to_the_table(self):
        driven = measure_set(
            ELEMENTS, ALL, 8, 0.5, "none", 0.05,
            driving_weights={"body": 0.0, "ears": 0.0, "fur": 0.0},
        )
        plain = measure_set(ELEMENTS, ALL, 8, 0.5, "none", 0.05)
        self.assertEqual(driven, plain)

    def test_both_weight_sources_are_declared(self):
        self.assertEqual(set(WEIGHT_SOURCES), {"table", "vlm"})


class WeightAgreementTests(unittest.TestCase):
    NAMES = ("ears", "body", "head")

    def _table_weights(self):
        entries = load_weight_table("rabbit")["elements"]
        return [entries[name]["weight"] for name in self.NAMES]

    def _report(self, weights):
        return report_weight_agreement(
            ["rabbit"],
            {("rabbit", "rabbit_0"): {
                "vlm_weights": dict(zip(self.NAMES, weights))
            }},
        )

    def test_a_proportional_vector_reports_no_distance(self):
        report = self._report([value / 200 for value in self._table_weights()])
        self.assertIn("rabbit", report)
        self.assertIn("0.000  1.000  1.00", report)

    def test_a_reversed_ranking_reports_a_negative_correlation(self):
        report = self._report(list(reversed(self._table_weights())))
        self.assertIn("-1.000", report)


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
