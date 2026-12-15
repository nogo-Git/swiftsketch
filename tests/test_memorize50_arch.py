import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import memorize50_arch as ma  # noqa: E402


class TestMemorize50Arch(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(ma.FLAGS[ma.FLAGS.index("--lr") + 1], "5e-5")
        self.assertEqual(ma.m.OUT, ma.OUT)
        self.assertEqual(ma.m.TOTAL, 40000)
        self.assertNotIn("--init_checkpoint", ma.FLAGS)

    def test_diverged(self):
        rows = [{"step": s, "loss": v} for s, v in [(500, 3.0), (1000, 1.0), (2500, 0.5), (3000, 0.8),
                                                    (3500, 0.8), (4000, 0.4)]]
        self.assertEqual(ma.diverged(rows), "")  # 2 rows above 0.75 only
        rows.insert(5, {"step": 3700, "loss": 0.9})
        self.assertIn("step 3700", ma.diverged(rows))
        early = [{"step": 50, "loss": 1.0}, {"step": 100, "loss": 2.0}, {"step": 150, "loss": 2.0},
                 {"step": 200, "loss": 2.0}]
        self.assertEqual(ma.diverged(early), "")  # before step 2,000
        self.assertIn("nan", ma.diverged([{"step": 50, "loss": "nan"}]))

    def test_outline_drop(self):
        hist = [{16: 0.5, 24: 0.5, 32: 0.5}, {16: 0.8, 24: 0.8, 32: 0.8}]
        self.assertEqual(ma.outline_drop([], {16: 0.1, 24: 0.1, 32: 0.1}), "")
        self.assertEqual(ma.outline_drop(hist, {16: 0.7, 24: 0.7, 32: 0.65}), "")
        self.assertIn("mean", ma.outline_drop(hist, {16: 0.6, 24: 0.6, 32: 0.6}))
        self.assertIn("n = 32", ma.outline_drop(hist, {16: 0.8, 24: 0.8, 32: 0.54}))

    def test_converged(self):
        self.assertTrue(ma.converged(0.30, 0.295, 6.0, 5.9))
        self.assertFalse(ma.converged(0.30, 0.28, 6.0, 5.9))  # loss still 6.7 % better
        self.assertFalse(ma.converged(0.30, 0.299, 6.0, 5.5))  # t1 still moving

    def test_window_loss(self):
        rows = [{"step": s, "loss": s / 1000} for s in range(50, 2001, 50)]
        self.assertAlmostEqual(ma.window_loss(rows, 2000), sum(s / 1000 for s in range(1550, 2001, 50)) / 10)


if __name__ == "__main__":
    unittest.main()
