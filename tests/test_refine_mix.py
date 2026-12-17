import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import refine_mix as rm  # noqa: E402


class TestRefineMix(unittest.TestCase):
    def test_mix(self):
        a, b = np.zeros((2, 4, 2)), np.ones((2, 4, 2))
        self.assertTrue(np.allclose(rm.mix(a, b, 0.25), 0.25))
        self.assertTrue(np.allclose(rm.mix(a, b, 0.0), a))
        self.assertTrue(np.allclose(rm.mix(a, b, 1.0), b))

    def test_pick(self):
        a, b = np.zeros((3, 4, 2)), np.ones((3, 4, 2))
        p = rm.pick(a, b, [True, False, True])
        self.assertTrue(np.all(p[0] == 1) and np.all(p[1] == 0) and np.all(p[2] == 1))

    def test_on_outline(self):
        # one stroke along y = 100 (on the outline row) and one along y = 300, on a 512 canvas
        svg = ('<svg width="512" height="512"><path d="M 50 100 C 100 100 200 100 300 100"/>'
               '<path d="M 50 300 C 100 300 200 300 300 300"/></svg>')
        dist = np.full((512, 512), 50.0)
        dist[98:103, :] = 0.0
        self.assertEqual(rm.on_outline(svg, dist, (512, 512)), [True, False])


if __name__ == "__main__":
    unittest.main()
