import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tolerance_strokes as ts  # noqa: E402


class TestTolerance(unittest.TestCase):
    def test_recalls_and_summary(self):
        c = np.zeros((10, 10), bool)
        c[0, :] = True  # 10 px
        dist = np.tile(np.arange(10, dtype=float), (10, 1))  # x px from the ink at column 0
        rec = ts.recalls_at({"eye": c, "nose": c}, dist, tols=(2, 4))
        self.assertAlmostEqual(rec[2]["eye"], 0.3)
        self.assertAlmostEqual(rec[4]["nose"], 0.5)
        s = ts.summarize({"eye": 0.2, "head": 0.6})
        self.assertAlmostEqual(s["R_elem"], 0.4)
        self.assertAlmostEqual(s["eyes"], 0.2)
        self.assertTrue(np.isnan(s["nose"]))

    def test_svg_512(self):
        text = '<svg width="224" height="224"><path d="M 112 0 C 1 2 3 4 5 6" stroke-width="2.0"/></svg>'
        out = ts.svg_512(text)
        self.assertIn('d="M 256.0 0.0 C', out)
        self.assertIn('stroke-width="2.0"', out)
        self.assertEqual(ts.svg_512(text.replace("224", "512")), text.replace("224", "512"))

    def test_outline_strokes(self):
        dist = np.full((20, 20), 9.0)
        dist[:, :3] = 0.0
        on = np.array([[1.0, y] for y in range(10)])
        off = np.array([[15.0, y] for y in range(10)])
        self.assertEqual(ts.outline_strokes([("a", 1, on), ("b", 1, off)], dist, (20, 20)), 1)

    def test_summaries(self):
        rows = [{"group": "g", "set": "train", "method": m, "n": 16, "sample": s, "tol": 4, "R_elem": v,
                 "eyes": v, "nose": float("nan")}
                for m, s, v in (("teacher_V2", "a", 0.8), ("teacher_V2", "b", 0.4), ("iii500", "a", 0.6),
                                ("iii500", "b", 0.3))]
        got = {(r[2], r[5]): r for r in ts.retention_table(rows)}
        self.assertAlmostEqual(got[("iii500", "R_elem")][8], 0.75)
        k = [{"set": "train", "method": m, "n": 16, "sample": s, "element": "eyes", "k": v}
             for m, s, v in (("teacher_V2", "a", 2), ("teacher_V2", "b", 2), ("iii500", "a", 1), ("iii500", "b", 0))]
        (row,) = ts.stroke_summary(k)
        self.assertEqual(row[4:], (2, 0.5, 2.0, 0.25, 0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
