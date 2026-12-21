import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eye_zoom as ez  # noqa: E402
import eye_zoom_v2 as ez2  # noqa: E402


def curve_error(a, b, m=200):
    t = np.linspace(0, 1, m)
    pa, pb = ez.bernstein(t) @ a, ez.bernstein(t) @ b
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    return max(d.min(1).max(), d.min(0).max())


class InverseTest(unittest.TestCase):
    def test_fit_recovers_cubic(self):
        ctrl = np.array([[0.0, 0.0], [10.0, 30.0], [40.0, -5.0], [50.0, 10.0]])
        t = np.linspace(0, 1, 64)
        self.assertLess(np.abs(ez2.fit_cubic_iter(ez.bernstein(t) @ ctrl, t) - ctrl).max(), 1e-8)

    def test_identity_warp(self):
        ctrl = np.array([[200.0, 200.0], [220.0, 240.0], [260.0, 190.0], [280.0, 215.0]])
        w = ez.Warp([[240.0, 210.0]], [60.0], 1.0)
        self.assertLess(np.abs(ez2.inverse_dense(ctrl, w) - ctrl).max(), 1e-8)

    def test_dense_beats_control_points(self):
        ctrl = np.array([[200.0, 200.0], [220.0, 240.0], [260.0, 190.0], [280.0, 215.0]])
        w = ez.Warp([[240.0, 210.0]], [60.0], 3.0)
        q = ez2.forward_fit(ctrl, w)
        old = curve_error(w.inverse(q), ctrl)
        new = curve_error(ez2.inverse_dense(q, w), ctrl)
        self.assertLess(new, old)

    def test_recalls(self):
        outline = np.zeros((20, 20), dtype=bool)
        outline[0, :] = True
        ink = np.zeros((20, 20), dtype=bool)
        ink[5, :10] = True
        c = np.zeros((20, 20), dtype=bool)
        c[6, :] = True
        r = ez2.recalls(outline, {"eyes": c}, ink, tols=(4,))
        self.assertAlmostEqual(r[4]["eyes"], 13 / 20)
        self.assertEqual(r[4]["R_out"], 0.0)


if __name__ == "__main__":
    unittest.main()
