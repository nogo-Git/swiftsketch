import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import guide_scale as gs  # noqa: E402
import train_refine_stages as trs  # noqa: E402


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "method", "n", "class", "sample", "F4", "R_out", "R_elem",
                                          "Recognition"])
        w.writeheader()
        w.writerows(rows)


def row(s, method, sample, v):
    return {"set": s, "method": method, "n": 16, "class": "cat", "sample": sample, "F4": v, "R_out": v,
            "R_elem": v, "Recognition": v}


class TestGuideScale(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = gs.LOCAL, gs.HOME_TRS, trs.OUT

    def tearDown(self):
        import shutil
        gs.LOCAL, gs.HOME_TRS, trs.OUT = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_use_links(self):
        gs.LOCAL, gs.HOME_TRS = self.tmp / "local", self.tmp / "home"
        out = gs.use(1.5)
        self.assertEqual(out, self.tmp / "local/g1.5")
        self.assertEqual(trs.OUT, out)
        self.assertTrue((out / "refs").is_symlink())
        self.assertEqual(Path((out / "lists").readlink()), self.tmp / "home/lists")
        gs.use(1.5)  # again: the links are kept

    def test_retention_table(self):
        home = self.tmp / "home.csv"
        write(home, [row("train", "teacher_V2", "a", 0.8), row("train", "teacher_V2", "b", 0.4)])
        g = self.tmp / "g.csv"
        write(g, [row("train", "iii500", "a", 0.4), row("train", "iii500", "b", 0.2)])
        t = gs.table({16: gs.means(home)}, {1.0: {16: gs.means(g)}})
        got = {(s, m, n, mm): v for s, m, n, mm, v in t}
        self.assertAlmostEqual(got[("train", "iii500", 16, "R_elem")][1.0], 0.5)
        self.assertAlmostEqual(got[("train", "iii500", 16, "F4")][1.0], 0.3)
        self.assertEqual(got[("train", "F1", 16, "R_elem")], {})


if __name__ == "__main__":
    unittest.main()
