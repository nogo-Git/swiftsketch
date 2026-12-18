import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eye_zoom as ez  # noqa: E402


class WarpTest(unittest.TestCase):
    def test_g(self):
        R, s = 50.0, 3.0
        self.assertAlmostEqual(float(ez.g(np.array(1e-6), R, s)) / 1e-6, s, places=4)
        self.assertAlmostEqual(float(ez.g(np.array(R), R, s)), R)
        r = np.linspace(0, 2 * R, 2001)
        self.assertTrue(np.all(np.diff(ez.g(r, R, s)) > 0))
        self.assertTrue(np.allclose(ez.g(r[r >= R], R, s), r[r >= R]))

    def test_inverse(self):
        rng = np.random.default_rng(0)
        w = ez.Warp([[200.0, 180.0], [240.0, 185.0]], [60.0, 45.0], 3.0)
        p = rng.uniform(100, 350, size=(500, 2))
        self.assertLess(np.abs(w.inverse(w.forward(p)) - p).max(), 1e-8)
        self.assertLess(np.abs(w.forward(w.inverse(p)) - p).max(), 1e-8)
        far = np.array([[10.0, 10.0], [500.0, 20.0]])
        self.assertTrue(np.array_equal(w.forward(far), far))

    def test_centre_magnified(self):
        w = ez.Warp([[256.0, 256.0]], [60.0], 2.0)
        q = w.forward(np.array([[258.0, 256.0]]))
        self.assertAlmostEqual(q[0, 0] - 256.0, 2 * (1 + (1 - 2 / 60) ** 2), places=6)

    def test_identity_image(self):
        img = np.random.default_rng(1).integers(0, 256, size=(512, 512, 3)).astype(np.uint8)
        w = ez.Warp([[256.0, 256.0]], [60.0], 1.0)
        self.assertTrue(np.array_equal(ez.warp_image(img, w), img))

    def test_fit_cubic(self):
        ctrl = np.array([[0.0, 0.0], [10.0, 30.0], [40.0, -5.0], [50.0, 10.0]])
        t = np.linspace(0, 1, 64)
        self.assertLess(np.abs(ez.fit_cubic(ez.bernstein(t) @ ctrl, t) - ctrl).max(), 1e-9)
        same = ez.roundtrip_segment(ctrl, ez.Warp([[25.0, 5.0]], [40.0], 1.0))
        self.assertLess(np.abs(same - ctrl).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
