"""The static budget-pressure measurement behind the beta decision."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_weight_table import load_weight_table  # noqa: E402
from measure_budget_pressure import (  # noqa: E402
    DEFAULT_CLASSES,
    DEFAULT_INSTANCES,
    drop_for_budget,
    element_budget,
    largest_feasible_beta,
)


class ElementBudgetTests(unittest.TestCase):
    def test_beta_half_leaves_half_the_budget_to_the_elements(self):
        self.assertEqual(element_budget(16, 0.5), 8)
        self.assertEqual(element_budget(24, 0.5), 12)
        self.assertEqual(element_budget(32, 0.5), 16)

    def test_beta_zero_leaves_everything_to_the_elements(self):
        self.assertEqual(element_budget(32, 0.0), 32)


class DropForBudgetTests(unittest.TestCase):
    ELEMENTS = [
        {"element": "ears", "weight": 30, "instances": 2},
        {"element": "legs", "weight": 10, "instances": 4},
        {"element": "body", "weight": 40, "instances": 1},
        {"element": "tail", "weight": 20, "instances": 1},
    ]

    def test_nothing_is_dropped_when_the_floors_fit(self):
        kept, dropped = drop_for_budget(self.ELEMENTS, 8)
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 4)

    def test_the_lowest_weight_element_goes_first(self):
        kept, dropped = drop_for_budget(self.ELEMENTS, 4)
        self.assertEqual(dropped, ["legs"])
        self.assertLessEqual(sum(item["instances"] for item in kept), 4)

    def test_dropping_continues_until_the_floors_fit(self):
        # ears(2) + body(1) still overruns a budget of two, so ears goes too.
        kept, dropped = drop_for_budget(self.ELEMENTS, 2)
        self.assertEqual(dropped, ["legs", "tail", "ears"])
        self.assertEqual([item["element"] for item in kept], ["body"])
        self.assertEqual(sum(item["instances"] for item in kept), 1)

    def test_a_budget_of_three_keeps_the_two_heaviest(self):
        kept, dropped = drop_for_budget(self.ELEMENTS, 3)
        self.assertEqual(dropped, ["legs", "tail"])
        self.assertEqual([item["element"] for item in kept], ["ears", "body"])
        self.assertEqual(sum(item["instances"] for item in kept), 3)

    def test_ties_break_on_the_element_name(self):
        elements = [
            {"element": "b", "weight": 5, "instances": 2},
            {"element": "a", "weight": 5, "instances": 2},
            {"element": "c", "weight": 90, "instances": 1},
        ]
        _, dropped = drop_for_budget(elements, 3)
        self.assertEqual(dropped, ["a"])


class LargestFeasibleBetaTests(unittest.TestCase):
    ROWS = [
        {"class_name": "small", "sum_instances": 4},
        {"class_name": "large", "sum_instances": 21},
    ]

    def test_reports_the_binding_class_and_the_exact_threshold(self):
        result = largest_feasible_beta(self.ROWS, [24, 32])
        self.assertEqual(result[24], (0.125, "large", 21))
        self.assertEqual(result[32], (11 / 32, "large", 21))

    def test_reports_impossible_when_the_whole_budget_is_too_small(self):
        beta, binding, needed = largest_feasible_beta(self.ROWS, [16])[16]
        self.assertIsNone(beta)
        self.assertEqual((binding, needed), ("large", 21))


class InstanceEstimateTests(unittest.TestCase):
    def test_every_table_element_has_an_instance_estimate(self):
        counts = json.loads(Path(DEFAULT_INSTANCES).read_text(encoding="utf-8"))
        self.assertTrue(counts["_meta"]["estimated"])
        for class_name in DEFAULT_CLASSES:
            with self.subTest(class_name):
                table = load_weight_table(class_name)
                self.assertEqual(
                    set(counts[class_name]), set(table["elements"]),
                    "instance estimates must cover the weight table exactly",
                )
                for name, value in counts[class_name].items():
                    self.assertIsInstance(value, int)
                    self.assertGreaterEqual(value, 1, name)


if __name__ == "__main__":
    unittest.main()
