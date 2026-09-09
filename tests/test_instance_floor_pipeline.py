"""instance_floor and instance_placement as wired into the initialiser."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import config  # noqa: E402
from semantic_init import (  # noqa: E402
    DEFAULT_INSTANCE_FLOOR,
    DEFAULT_INSTANCE_PLACEMENT,
    DEFAULT_WEIGHT_THRESHOLD,
    allocate,
    allocate_instances,
    build_semantic_initial_points,
)


def _rect(size, top, bottom, left, right):
    mask = np.zeros(size, dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    return mask


class DefaultsTests(unittest.TestCase):
    def test_the_cli_defaults_reproduce_the_historical_behaviour(self):
        args = config.build_parser().parse_args([])
        self.assertEqual(args.instance_floor, DEFAULT_INSTANCE_FLOOR)
        self.assertEqual(args.instance_placement, DEFAULT_INSTANCE_PLACEMENT)
        self.assertEqual(args.instance_floor, "per_element")
        self.assertEqual(args.instance_placement, "proportional")
        self.assertEqual(args.outline_budget_ratio, 0.5)
        self.assertEqual(args.weight_threshold, DEFAULT_WEIGHT_THRESHOLD)
        self.assertEqual(args.weight_threshold, 0.05)


class AllocateInstancesTests(unittest.TestCase):
    SIZES = [100.0, 60.0, 30.0, 10.0]

    def test_proportional_is_the_historical_length_weighted_split(self):
        np.testing.assert_array_equal(
            allocate_instances(self.SIZES, 10, "proportional"),
            allocate(self.SIZES, 10, min_per_part=0, w_thresh=np.inf),
        )

    def test_top_k_covers_the_largest_contours_one_stroke_each(self):
        np.testing.assert_array_equal(
            allocate_instances(self.SIZES, 3, "top_k"), [1, 1, 1, 0]
        )
        np.testing.assert_array_equal(
            allocate_instances(self.SIZES, 1, "top_k"), [1, 0, 0, 0]
        )

    def test_top_k_spreads_the_surplus_once_every_contour_is_covered(self):
        allocation = allocate_instances(self.SIZES, 8, "top_k")
        self.assertTrue((allocation >= 1).all())
        self.assertEqual(int(allocation.sum()), 8)
        self.assertEqual(int(allocation[0]), int(allocation.max()))

    def test_top_k_is_not_an_instance_level_floor(self):
        """k < m must leave the shortest m - k contours with nothing."""
        for k in range(1, len(self.SIZES)):
            with self.subTest(k=k):
                allocation = allocate_instances(self.SIZES, k, "top_k")
                np.testing.assert_array_equal(
                    allocation, [1] * k + [0] * (len(self.SIZES) - k)
                )

    def test_top_k_spreads_only_the_surplus_by_length(self):
        """k > m gives one each, then shares k - m in proportion to length."""
        sizes = [100.0, 60.0, 30.0, 10.0]
        allocation = allocate_instances(sizes, 14, "top_k")
        surplus = allocate(sizes, 14 - len(sizes), min_per_part=0, w_thresh=np.inf)
        np.testing.assert_array_equal(allocation, np.array([1, 1, 1, 1]) + surplus)

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            allocate_instances(self.SIZES, 4, "largest")


class InitialiserTests(unittest.TestCase):
    SIZE = (64, 64)
    PART_MASKS = {
        "ears": _rect(SIZE, 14, 28, 14, 28),
        "eyes": _rect(SIZE, 34, 42, 34, 42),
        "tail": _rect(SIZE, 34, 42, 14, 22),
    }

    def _run(self, total_points, **kwargs):
        result = build_semantic_initial_points(
            mask=_rect(self.SIZE, 8, 56, 8, 56),
            total_points=total_points,
            canvas_width=self.SIZE[1],
            canvas_height=self.SIZE[0],
            parts_text="outline,ears,eyes,tail",
            weights_text="outline=1.0,ears=0.8,eyes=0.15,tail=0.05",
            part_masks=self.PART_MASKS,
            return_metadata=True,
            **kwargs,
        )
        self.assertIsNotNone(result)
        points, _, parts, _ = result
        return points, parts

    def test_the_defaults_match_an_explicit_historical_call(self):
        for total_points in (8, 16, 24, 32):
            with self.subTest(n=total_points):
                base, base_parts = self._run(total_points)
                explicit, explicit_parts = self._run(
                    total_points,
                    instance_floor="per_element",
                    instance_placement="proportional",
                    weight_threshold=0.05,
                )
                np.testing.assert_array_equal(base, explicit)
                self.assertEqual(base_parts, explicit_parts)

    def test_no_floor_lets_a_light_element_reach_zero_strokes(self):
        _, floored = self._run(
            16, outline_budget_ratio=0.5, instance_floor="per_element"
        )
        _, unfloored = self._run(
            16, outline_budget_ratio=0.5, instance_floor="none"
        )
        self.assertGreaterEqual(floored.count("tail"), 1)
        self.assertEqual(unfloored.count("tail"), 0)
        self.assertGreater(unfloored.count("ears"), floored.count("ears"))
        self.assertEqual(len(unfloored), 16)

    def test_no_floor_never_fails_however_tight_the_budget(self):
        for total_points in range(2, 20):
            with self.subTest(n=total_points):
                points, parts = self._run(
                    total_points, outline_budget_ratio=0.5, instance_floor="none"
                )
                self.assertEqual(len(points), total_points)
                self.assertEqual(len(parts), total_points)

    def test_per_instance_reserves_a_stroke_for_every_instance(self):
        _, parts = self._run(
            32,
            outline_budget_ratio=0.5,
            instance_floor="per_instance",
            instance_counts={"ears": 2, "eyes": 4, "tail": 1},
        )
        self.assertGreaterEqual(parts.count("eyes"), 4)
        self.assertGreaterEqual(parts.count("ears"), 2)

    def test_an_unknown_floor_is_rejected(self):
        with self.assertRaises(ValueError):
            self._run(16, instance_floor="per_stroke")


if __name__ == "__main__":
    unittest.main()
