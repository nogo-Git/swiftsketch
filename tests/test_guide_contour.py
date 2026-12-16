import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import guide_contour as gc  # noqa: E402


class TestConfigs(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(gc.parse_config("base"), (0, 0.0, False))
        self.assertEqual(gc.parse_config("k6_s1"), (6, 1.0, False))
        self.assertEqual(gc.parse_config("k11_s0.5_swap"), (11, 0.5, True))

    def test_tune_configs(self):
        c = gc.tune_configs()
        self.assertEqual(c[0], "base")
        self.assertEqual(len(c), 10)
        self.assertIn("k3_s0.5", c)
        self.assertIn("k11_s2", c)
        for name in c[1:]:
            k, s, swap = gc.parse_config(name)
            self.assertIn(k, gc.KS)
            self.assertIn(s, gc.STEPS_PX)
            self.assertFalse(swap)

    def test_partner(self):
        rows = [("a", "1"), ("a", "2"), ("b", "3"), ("a", "4"), ("b", "5")]
        p = gc.partner(rows)
        self.assertEqual(p, [1, 3, 4, 0, 2])
        for i, j in enumerate(p):
            self.assertNotEqual(i, j)
            self.assertEqual(rows[i][0], rows[j][0])


class TestGuidance(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def test_frame(self):
        x = self.torch.tensor([-1.0, 0.0, 1.0]) * 2.0
        px = gc.to_px(x, 2.0)
        self.assertTrue(self.torch.allclose(px, self.torch.tensor([0.0, 256.0, 512.0])))
        self.assertTrue(self.torch.allclose(gc.from_px(px, 2.0), x))

    def test_bezier_ends(self):
        px = self.torch.rand(2, 3, 4, 2) * 512
        pts = gc.bezier(px, 16).reshape(2, 3, 16, 2)
        self.assertTrue(self.torch.allclose(pts[:, :, 0], px[:, :, 0]))
        self.assertTrue(self.torch.allclose(pts[:, :, -1], px[:, :, 3]))

    def test_loss(self):
        t = self.torch
        line = t.stack([t.linspace(0, 100, 101), t.full((101,), 50.0)], 1)
        near = [t.stack([t.linspace(0, 100, 101), t.full((101,), 60.0)], 1)]  # 10 px away
        far = [t.stack([t.linspace(0, 100, 101), t.full((101,), 200.0)], 1)]  # beyond RADIUS
        within = [t.stack([t.linspace(0, 100, 101), t.full((101,), 53.0)], 1)]  # inside TAU
        self.assertAlmostEqual(gc.contour_loss(line, near).item(), 36.0, places=3)
        self.assertEqual(gc.contour_loss(line, far).item(), 0.0)
        self.assertEqual(gc.contour_loss(line, within).item(), 0.0)

    def test_guide_moves_toward_and_caps(self):
        t = self.torch
        px = t.tensor([[[[0.0, 50.0], [33.0, 50.0], [66.0, 50.0], [100.0, 50.0]]]])
        target = [[t.stack([t.linspace(0, 100, 101), t.full((101,), 60.0)], 1)]]
        moved = gc.guide_px(px, target, 1.0, inner=10)
        step = (moved - px).norm(dim=-1)
        self.assertLessEqual(step.max().item(), 1.0 + 1e-4)
        self.assertGreater(step.max().item(), 0.5)
        self.assertTrue((moved[..., 1] >= px[..., 1] - 1e-6).all())
        before = gc.contour_loss(gc.bezier(px)[0], target[0]).item()
        after = gc.contour_loss(gc.bezier(moved)[0], target[0]).item()
        self.assertLess(after, before)

    def test_guide_no_target_no_move(self):
        t = self.torch
        px = t.rand(1, 2, 4, 2) * 50
        far = [[t.tensor([[500.0, 500.0]])]]
        self.assertTrue(t.equal(gc.guide_px(px, far, 2.0), px))

    def test_contour_points(self):
        outline = np.zeros((8, 8), bool)
        outline[2, 3] = True
        el = np.zeros((8, 8), bool)
        el[np.arange(8), 1] = True
        groups = gc.contour_points(outline, {"eye": el}, max_pts=4)
        self.assertEqual(groups[0].tolist(), [[3.5, 2.5]])
        self.assertEqual(len(groups[1]), 4)
        self.assertTrue(np.all(groups[1][:, 0] == 1.5))


class TestChoice(unittest.TestCase):
    @staticmethod
    def cell(f4=0.4, ro=0.7, re=0.5, rec=0.6):
        return {"F4": f4, "R_out": ro, "R_elem": re, "Recognition": rec}

    def table(self, **over):
        return {n: {m: self.cell(**over) for m in gc.METHODS} for n in gc.NS}

    def test_admissible(self):
        base = self.table()
        self.assertTrue(gc.admissible(base, self.table(re=0.6)))
        self.assertTrue(gc.admissible(base, self.table(ro=0.695)))
        self.assertFalse(gc.admissible(base, self.table(ro=0.68)))
        self.assertFalse(gc.admissible(base, self.table(rec=0.585)))
        self.assertFalse(gc.admissible(base, self.table(f4=0.399)))
        self.assertTrue(gc.admissible(base, self.table(f4=0.3996)))
        cand = self.table()
        cand[24]["raw_iii500"] = self.cell(ro=0.1)  # the raw output is not judged
        self.assertTrue(gc.admissible(base, cand))

    def test_pick(self):
        tab = {"base": self.table(), "k3_s1": self.table(re=0.55), "k6_s1": self.table(re=0.6, ro=0.6),
               "k3_s2": self.table(re=0.52)}
        best, rank = gc.pick(tab)
        self.assertEqual(best, "k3_s1")
        self.assertEqual({c for c, ok, _ in rank if not ok}, {"k6_s1"})
        tab = {"base": self.table(), "k6_s1": self.table(re=0.6, ro=0.6)}
        self.assertIsNone(gc.pick(tab)[0])


if __name__ == "__main__":
    unittest.main()
