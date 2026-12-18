import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eye_size  # noqa: E402


class MaskSizesTest(unittest.TestCase):
    def test_two_eyes(self):
        m = np.zeros((512, 512), dtype=bool)
        m[100:110, 100:130] = True  # 10 x 30, the larger eye
        m[100:108, 200:210] = True  # 8 x 10
        s = eye_size.mask_sizes(m)
        self.assertEqual(s["area_512"], 380)
        self.assertEqual(s["comps"], 2)
        self.assertEqual(s["eye_area_512"], 300)
        self.assertEqual(s["eye_short_512"], 10)
        self.assertAlmostEqual(s["eye_short_224"], 10 * 224 / 512)
        self.assertAlmostEqual(s["eye_short_cells"], 10 * 224 / 512 / 16)

    def test_cells_touched(self):
        m = np.zeros((512, 512), dtype=bool)
        m[0:36, 0:36] = True  # 36 px at 512 = 15.75 px at 224: one cell
        self.assertEqual(eye_size.mask_sizes(m)["cells_touched"], 1)
        m[0:40, 0:40] = True  # crosses into the next cell on both axes
        self.assertEqual(eye_size.mask_sizes(m)["cells_touched"], 4)

    def test_empty(self):
        self.assertIsNone(eye_size.mask_sizes(np.zeros((512, 512), dtype=bool)))

    def test_quartiles(self):
        q = eye_size.quartile_of([5, 1, 3, 2, 8, 7, 6, 4])
        self.assertEqual(list(q), [2, 0, 1, 0, 3, 3, 2, 1])


if __name__ == "__main__":
    unittest.main()
