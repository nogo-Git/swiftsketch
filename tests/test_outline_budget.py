"""The outline budget share beta, and the guarantee that 0.5 changes nothing."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from semantic_init import build_semantic_initial_points, outline_split


def _rect(size, top, bottom, left, right):
    mask = np.zeros(size, dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    return mask


class OutlineSplitTests(unittest.TestCase):
    def test_split_always_sums_to_the_budget(self):
        for total in range(0, 65):
            for beta in (0.0, 0.05, 0.25, 0.5, 0.75, 1.0):
                with self.subTest(total=total, beta=beta):
                    outline, elements = outline_split(total, beta)
                    self.assertEqual(outline + elements, total)
                    self.assertGreaterEqual(outline, 0)
                    self.assertGreaterEqual(elements, 0)

    def test_the_extremes_give_the_whole_budget_to_one_side(self):
        self.assertEqual(outline_split(16, 0.0), (0, 16))
        self.assertEqual(outline_split(16, 1.0), (16, 0))

    def test_half_splits_evenly(self):
        self.assertEqual(outline_split(16, 0.5), (8, 8))
        self.assertEqual(outline_split(24, 0.5), (12, 12))
        self.assertEqual(outline_split(32, 0.5), (16, 16))

    def test_beta_outside_the_unit_interval_is_rejected(self):
        for beta in (-0.1, 1.1):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                outline_split(16, beta)


class AutoPathRegressionTests(unittest.TestCase):
    """The auto path always yields outline=1.0 and element weights summing to 1."""

    SIZE = (64, 64)

    def _points(self, total_points, weights_text, outline_budget_ratio):
        result = build_semantic_initial_points(
            mask=_rect(self.SIZE, 8, 56, 8, 56),
            total_points=total_points,
            canvas_width=self.SIZE[1],
            canvas_height=self.SIZE[0],
            parts_text="outline,ears,eyes",
            weights_text=weights_text,
            part_masks={
                "ears": _rect(self.SIZE, 14, 28, 14, 28),
                "eyes": _rect(self.SIZE, 34, 48, 34, 48),
            },
            return_metadata=True,
            outline_budget_ratio=outline_budget_ratio,
        )
        self.assertIsNotNone(result)
        points, _, parts, _ = result
        return points, parts

    def test_half_reproduces_the_historical_weight_derived_split(self):
        for weights_text in (
            "outline=1.0,ears=0.6,eyes=0.4",
            "outline=1.0,ears=0.5,eyes=0.5",
            "outline=1.0,ears=0.9,eyes=0.1",
            "outline=1.0,ears=0.04,eyes=0.96",
        ):
            for total_points in (1, 2, 3, 7, 16, 17, 24, 32, 33, 64):
                with self.subTest(weights=weights_text, n=total_points):
                    legacy, legacy_parts = self._points(
                        total_points, weights_text, None
                    )
                    beta, beta_parts = self._points(
                        total_points, weights_text, 0.5
                    )
                    np.testing.assert_array_equal(legacy, beta)
                    self.assertEqual(legacy_parts, beta_parts)

    def test_lowering_beta_moves_strokes_from_the_outline_to_the_elements(self):
        weights_text = "outline=1.0,ears=0.6,eyes=0.4"
        counts = {}
        for beta in (0.5, 0.25, 0.0):
            _, parts = self._points(32, weights_text, beta)
            counts[beta] = parts.count("outline")
        self.assertEqual(counts[0.5], 16)
        self.assertEqual(counts[0.25], 8)
        self.assertEqual(counts[0.0], 0)

    def test_a_manual_weight_list_keeps_following_semantic_weights(self):
        """Documents why painter_params passes None for a manual part list."""
        legacy, _ = self._points(32, "outline=1.0,ears=3.0,eyes=2.0", None)
        beta, _ = self._points(32, "outline=1.0,ears=3.0,eyes=2.0", 0.5)
        self.assertFalse(np.array_equal(legacy, beta))


if __name__ == "__main__":
    unittest.main()
