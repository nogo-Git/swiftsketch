"""allocate_elements: the three instance-floor policies."""

from pathlib import Path
import random
import sys
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from semantic_init import (
    DEFAULT_INSTANCE_FLOOR,
    DEFAULT_WEIGHT_THRESHOLD,
    INSTANCE_FLOOR_MODES,
    allocate,
    allocate_elements,
)


def _allocate(weights, total, mode, counts=None, threshold=DEFAULT_WEIGHT_THRESHOLD):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return allocate_elements(weights, total, mode, counts, threshold)


class AllocationInvariantTests(unittest.TestCase):
    def test_every_mode_always_spends_the_whole_budget(self):
        rng = random.Random(0)
        for _ in range(300):
            size = rng.randint(1, 12)
            weights = [rng.randint(0, 40) for _ in range(size)]
            if sum(weights) == 0:
                weights[0] = 1
            counts = [rng.randint(1, 5) for _ in range(size)]
            total = rng.randint(1, 40)
            for mode in INSTANCE_FLOOR_MODES:
                with self.subTest(mode=mode, total=total, weights=weights):
                    allocation = _allocate(weights, total, mode, counts)
                    self.assertEqual(int(allocation.sum()), total)
                    self.assertTrue((allocation >= 0).all())

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            allocate_elements([1.0], 4, "per_stroke")


class NoFloorTests(unittest.TestCase):
    WEIGHTS = [50, 30, 15, 5]

    def test_the_budget_follows_the_weights(self):
        allocation = _allocate(self.WEIGHTS, 20, "none")
        np.testing.assert_array_equal(allocation, [10, 6, 3, 1])

    def test_low_weight_elements_reach_zero_under_a_tight_budget(self):
        allocation = _allocate(self.WEIGHTS, 4, "none")
        np.testing.assert_array_equal(allocation, [2, 1, 1, 0])
        self.assertEqual(int(allocation.sum()), 4)

    def test_a_budget_smaller_than_the_element_count_still_allocates(self):
        allocation = _allocate(self.WEIGHTS, 1, "none")
        self.assertEqual(int(allocation.sum()), 1)
        self.assertEqual(int(allocation[0]), 1)


class PerElementTests(unittest.TestCase):
    """per_element is the historical behaviour and stays bit identical."""

    def test_matches_the_historical_allocate_call(self):
        rng = random.Random(1)
        for _ in range(200):
            size = rng.randint(1, 12)
            weights = [rng.randint(0, 40) for _ in range(size)]
            if sum(weights) == 0:
                weights[0] = 1
            total = rng.randint(0, 40)
            with self.subTest(weights=weights, total=total):
                np.testing.assert_array_equal(
                    _allocate(weights, total, "per_element"),
                    allocate(weights, total, min_per_part=1, w_thresh=0.05),
                )

    def test_it_is_the_default(self):
        self.assertEqual(DEFAULT_INSTANCE_FLOOR, "per_element")
        np.testing.assert_array_equal(
            allocate_elements([50, 30, 20], 6),
            allocate([50, 30, 20], 6, min_per_part=1, w_thresh=0.05),
        )


class WeightThresholdTests(unittest.TestCase):
    """The threshold gates floors only, so two modes cannot see it at all."""

    # eighty per cent on one element pushes the rest under any sane threshold.
    WEIGHTS = [80, 10, 6, 4]
    COUNTS = [1, 1, 1, 1]

    def test_the_default_is_the_historical_value(self):
        self.assertEqual(DEFAULT_WEIGHT_THRESHOLD, 0.05)

    def test_no_floor_mode_ignores_the_threshold_entirely(self):
        for total in range(1, 30):
            with self.subTest(total=total):
                np.testing.assert_array_equal(
                    _allocate(self.WEIGHTS, total, "none", threshold=0.05),
                    _allocate(self.WEIGHTS, total, "none", threshold=0.0),
                )

    def test_per_instance_ignores_the_threshold_entirely(self):
        for total in range(1, 30):
            with self.subTest(total=total):
                np.testing.assert_array_equal(
                    _allocate(
                        self.WEIGHTS, total, "per_instance", self.COUNTS, 0.05
                    ),
                    _allocate(
                        self.WEIGHTS, total, "per_instance", self.COUNTS, 0.0
                    ),
                )

    def test_per_element_grants_a_floor_to_light_elements_only_at_zero(self):
        floored = _allocate(self.WEIGHTS, 4, "per_element", threshold=0.05)
        self.assertEqual(int(floored[3]), 0)
        opened = _allocate(self.WEIGHTS, 4, "per_element", threshold=0.0)
        self.assertTrue((opened >= 1).all())

    def test_a_negative_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            allocate_elements([1.0], 4, "per_element", None, -0.1)


class PerInstanceTests(unittest.TestCase):
    WEIGHTS = [50, 30, 15, 5]
    COUNTS = [1, 2, 4, 1]

    def test_each_element_gets_at_least_its_instance_count(self):
        allocation = _allocate(self.WEIGHTS, 20, "per_instance", self.COUNTS)
        for count, value in zip(self.COUNTS, allocation):
            self.assertGreaterEqual(int(value), count)
        self.assertEqual(int(allocation.sum()), 20)

    def test_without_counts_it_degenerates_to_one_per_element(self):
        allocation = _allocate([50, 30, 20], 6, "per_instance")
        self.assertTrue((allocation >= 1).all())

    def test_the_lowest_weight_element_is_shed_when_the_floors_overrun(self):
        allocation = _allocate(self.WEIGHTS, 7, "per_instance", self.COUNTS)
        self.assertEqual(int(allocation[3]), 0)
        self.assertEqual(int(allocation.sum()), 7)

    def test_shedding_warns_so_the_run_log_records_it(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            allocate_elements(self.WEIGHTS, 7, "per_instance", self.COUNTS)
        self.assertTrue(
            any("per_instance floors overran" in str(item.message)
                for item in caught)
        )

    def test_a_budget_below_every_floor_still_spends_the_budget(self):
        allocation = _allocate([50, 30], 1, "per_instance", [3, 2])
        self.assertEqual(int(allocation.sum()), 1)
        self.assertEqual(int(allocation[0]), 1)

    def test_mismatched_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            allocate_elements([1.0, 2.0], 4, "per_instance", [1])

    def test_counts_below_one_are_rejected(self):
        with self.assertRaises(ValueError):
            allocate_elements([1.0, 2.0], 4, "per_instance", [1, 0])


if __name__ == "__main__":
    unittest.main()
