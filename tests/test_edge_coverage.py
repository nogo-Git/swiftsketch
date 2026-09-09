from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from measure_edge_coverage import align_probability, load_foreground, measure


class EdgeCoverageTests(unittest.TestCase):
    def test_edge_coverage_uses_exact_cached_pixels_and_foreground(self):
        layer = np.zeros((9, 9), dtype=bool)
        layer[4, 4] = True
        edge = np.zeros((9, 9), dtype=np.float32)
        edge[4, 4] = edge[4, 6] = edge[4, 7] = edge[0, 0] = 1
        foreground = np.ones((9, 9), dtype=bool)
        foreground[0, 0] = False
        stats = measure(layer, edge, foreground, sigma=2)
        self.assertEqual(stats["n_layer1_px"], 1)
        self.assertEqual(stats["n_edge_px"], 3)
        self.assertEqual(stats["n_covered_px"], 2)
        self.assertEqual(stats["coverage"], 2 / 3)
        self.assertEqual(measure(layer, edge * 0, foreground)["coverage"], "")
        self.assertEqual(measure(layer * False, edge, foreground)["coverage"], 0)

    def test_reframe_uses_saved_crop_and_center(self):
        source = np.zeros((8, 8), dtype=np.float32)
        source[1:5, 2:6] = 1
        config = {"obj_bb": [2, 6, 1, 5], "new_width": 2, "new_height": 4}
        actual = align_probability(source, (8, 8), config)
        expected = np.zeros((8, 8), dtype=np.float32)
        expected[2:6, 3:5] = 1
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(align_probability(source, (8, 8), {}), source)

    def test_part_union_is_not_used_as_foreground(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "masks.npz", names=np.array(["ear"]), mask_0000=np.zeros((4, 4), dtype=np.uint8))
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(root / "mask.png")
            self.assertTrue(load_foreground(root, root, (4, 4)).all())


if __name__ == "__main__":
    unittest.main()
