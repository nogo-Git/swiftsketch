import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_refine_stages", ROOT / "tools/train_refine_stages.py")
trs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trs)


class ChooseTest(unittest.TestCase):
    def setUp(self):
        self.rows, self.runs = [], {}
        for cls in ("cat", "dog"):
            for i in range(30):
                name = f"{cls}_{i}.npz"
                self.rows.append([cls, name])
                group = "teacher_v2/runs" if i < 12 else "teacher_v2/expand_500/runs"
                self.runs[f"{cls}_{i}"] = trs.REPO / "outputs" / group / f"T16_s0/{cls}/{cls}_{i}/x"

    def test_groups_and_counts(self):
        picks = trs.choose(self.rows, self.runs, seed=1, per_group=5)
        for cls in ("cat", "dog"):
            self.assertEqual(len(picks[cls]["first"]), 5)
            self.assertEqual(len(picks[cls]["added"]), 5)
            self.assertTrue(all(int(f[4:-4]) < 12 for f in picks[cls]["first"]))
            self.assertTrue(all(int(f[4:-4]) >= 12 for f in picks[cls]["added"]))
            self.assertEqual((picks[cls]["first_total"], picks[cls]["added_total"]), (12, 18))

    def test_deterministic_and_order_free(self):
        a = trs.choose(self.rows, self.runs, seed=1, per_group=5)
        b = trs.choose(list(reversed(self.rows)), self.runs, seed=1, per_group=5)
        self.assertEqual(a, b)
        self.assertNotEqual(a, trs.choose(self.rows, self.runs, seed=2, per_group=5))


class RetentionTest(unittest.TestCase):
    def test_ratio_skips_undefined(self):
        s = np.array([0.2, 0.4, np.nan])
        t = np.array([0.4, 0.8, 0.5])
        self.assertAlmostEqual(trs.retention(s, t), 0.5)

    def test_bootstrap_interval_contains_difference(self):
        rng = np.random.default_rng(0)
        ta, tb = rng.uniform(0.5, 0.7, 100), rng.uniform(0.5, 0.7, 100)
        sa, sb = ta * 0.8, tb * 0.4
        lo, hi = trs.bootstrap_ratio_diff(sa, ta, sb, tb, reps=500)
        self.assertLess(lo, 0.4 + 1e-9)
        self.assertGreater(hi, 0.4 - 1e-9)


if __name__ == "__main__":
    unittest.main()
