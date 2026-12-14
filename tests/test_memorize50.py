import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import memorize50 as mem  # noqa: E402


class Memorize50Test(unittest.TestCase):
    def test_choose(self):
        rows = [(c, f"{c}_{i}.npz") for c in ("a", "b", "c", "d", "e", "f") for i in range(20)]
        first_of = {f: int(f.split("_")[1].split(".")[0]) < 10 for _, f in rows}
        picks = mem.choose(rows, first_of)
        self.assertEqual(len(picks), 50)
        self.assertEqual(picks, mem.choose(rows, first_of))
        per = {c: [f for x, f in picks if x == c] for c in "abcdef"}
        self.assertEqual(sorted(len(v) for v in per.values()), [8, 8, 8, 8, 9, 9])
        for v in per.values():
            k = sum(first_of[f] for f in v)
            self.assertIn(k, (len(v) // 2, (len(v) + 1) // 2))
        self.assertEqual(len(set(picks)), 50)

    def test_noise_and_distance(self):
        a = mem.noise_for(3, 16, 5, (16, 4, 2))
        self.assertTrue(np.array_equal(a.numpy(), mem.noise_for(3, 16, 5, (16, 4, 2)).numpy()))
        self.assertFalse(np.array_equal(a.numpy(), mem.noise_for(3, 16, 11, (16, 4, 2)).numpy()))
        x0 = np.zeros((2, 4, 2))
        pred = x0.copy()
        pred[1, :, 0] = 0.5
        np.testing.assert_allclose(mem.stroke_distance(pred, x0, 128), [0, 64])


if __name__ == "__main__":
    unittest.main()
