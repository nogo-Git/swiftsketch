import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import memorize50_lr as ml  # noqa: E402


class TestMemorize50Lr(unittest.TestCase):
    def test_lr_and_out(self):
        self.assertEqual(ml.m.TRAIN_FLAGS[ml.m.TRAIN_FLAGS.index("--lr") + 1], "1e-4")
        self.assertNotEqual(ml.OUT, ml.OLD)

    def test_diverged(self):
        rows = [{"step": 50 * (i + 1), "loss": v} for i, v in enumerate([0.4, 0.5, 0.53, 0.54, 0.3])]
        self.assertEqual(ml.diverged(rows), "")  # only 2 rows in a row above 0.52
        rows.insert(4, {"step": 999, "loss": 0.6})
        self.assertIn("step 999", ml.diverged(rows))
        self.assertIn("nan", ml.diverged([{"step": 50, "loss": "0.4"}, {"step": 100, "loss": "nan"}]))

    def test_outline_drop(self):
        base = {16: 0.9, 24: 0.9, 32: 0.9}
        self.assertEqual(ml.outline_drop(base, {16: 0.74, 24: 0.75, 32: 0.78}), "")
        self.assertIn("mean", ml.outline_drop(base, {16: 0.68, 24: 0.7, 32: 0.7}))
        self.assertIn("n = 24", ml.outline_drop(base, {16: 0.9, 24: 0.64, 32: 0.9}))

    def test_band_means(self):
        b = ml.band_means({t: float(t) for t in range(50)})
        self.assertEqual(b[(0, 4)], 2.0)
        self.assertEqual(b[(30, 49)], 39.5)


if __name__ == "__main__":
    unittest.main()
