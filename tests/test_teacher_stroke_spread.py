import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import teacher_stroke_spread as tss  # noqa: E402


class TeacherStrokeSpreadTest(unittest.TestCase):
    def test_parse_and_sample(self):
        svg = ('<svg><path d="M 0 0 C 10 0 20 0 30 0" stroke-width="5.0"/>'
               '<path d="M 1.5 -2e1 C 1 1 2 2 3 3 C 4 4 5 5 6 6"/></svg>')
        paths = tss.parse_paths(svg)
        self.assertEqual([p.shape for p in paths], [(1, 4, 2), (2, 4, 2)])
        self.assertEqual(paths[1][0][0].tolist(), [1.5, -20.0])
        self.assertEqual(paths[1][1][0].tolist(), [3.0, 3.0])
        pts = tss.sample_path(paths[0], 5)
        np.testing.assert_allclose(pts[:, 0], [0, 7.5, 15, 22.5, 30])

    def test_label_smallest_mask_and_assign(self):
        big = np.zeros((20, 20), bool)
        big[2:18, 2:18] = True
        small = np.zeros((20, 20), bool)
        small[8:12, 8:12] = True
        dil, areas = {"head": big, "eyes": small}, {"head": 256.0, "eyes": 16.0}
        pts = np.array([[9.5, 9.5], [3.5, 3.5], [19.5, 0.5], [-1, 5], [10.5, 10.5]])
        labels = tss.label_points(pts, dil, areas, (20, 20))
        self.assertEqual(list(labels), ["eyes", "head", tss.OTHER, tss.OTHER, "eyes"])
        self.assertEqual(tss.assign_stroke(labels, areas), ("eyes", 0.4))
        tie = np.array(["head", "eyes"], dtype=object)
        self.assertEqual(tss.assign_stroke(tie, areas)[0], "eyes")
        tie = np.array(["head", tss.OTHER], dtype=object)
        self.assertEqual(tss.assign_stroke(tie, areas)[0], "head")

    def test_median_deviation(self):
        np.testing.assert_allclose(tss.median_deviation([1, 2, 6]), [1, 0, 4])
        np.testing.assert_allclose(tss.median_deviation([[0, 0], [3, 4], [1, 1]]), [np.sqrt(2), np.sqrt(13), 0])


if __name__ == "__main__":
    unittest.main()
