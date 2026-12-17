import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import data_scale as ds  # noqa: E402


class TestDataScale(unittest.TestCase):
    def test_nested(self):
        full = [(c, f"{c}_{i}.npz") for c in ds.CLASSES for i in range(30)]
        base = [(c, f"{c}_{i}.npz") for c in ds.CLASSES for i in range(2)]
        rows = ds.nested(full, base, 40, seed=1)
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(set(rows)), 40)
        self.assertEqual(rows[:len(base)], base)
        counts = sorted(sum(r[0] == c for r in rows) for c in ds.CLASSES)
        self.assertEqual(counts, [6, 6, 7, 7, 7, 7])
        self.assertEqual(ds.nested(full, base, 40, seed=1), rows)
        with self.assertRaises(ValueError):
            ds.nested(full, [(ds.CLASSES[0], f"x{i}") for i in range(10)], 12, seed=1)

    def test_runs(self):
        self.assertEqual(ds.steps_of("A200"), (5000, 10000, 20000, 40000))
        self.assertEqual(ds.steps_of("n50"), (2000, 5000, 10000))
        self.assertEqual(ds.train_set("n50"), "mem50")
        self.assertEqual(ds.train_set("B3000"), "train120")
        self.assertEqual(ds.model_path("B200", 0), ds.INIT)
        self.assertIn("--keep_last", ds.data_flags("B200"))
        self.assertEqual(ds.data_flags("B200")[ds.data_flags("B200").index("--keep_last") + 1], "2")

    def test_summarize(self):
        t = {("opt120", "a", 16): {"R_elem_4": "0.8", "R_elem_12": "1.0", "eyes": "0.5", "nose": "", "k_eyes": "2",
                                    "k_nose": ""},
             ("opt120", "b", 16): {"R_elem_4": "0.4", "R_elem_12": "1.0", "eyes": "0.5", "nose": "", "k_eyes": "2",
                                    "k_nose": ""}}
        s = [{"set": "opt120", "sample": "a", "n": "16", "R_elem_4": "0.6", "R_elem_12": "0.9", "eyes": "0.25",
              "nose": "", "k_eyes": "1", "k_nose": ""},
             {"set": "opt120", "sample": "b", "n": "16", "R_elem_4": "0.3", "R_elem_12": "0.9", "eyes": "0.25",
              "nose": "", "k_eyes": "0", "k_nose": ""}]
        out = ds.summarize_rows(s, t, {"a", "b"})
        self.assertAlmostEqual(out["R_elem_4"], 0.75)
        self.assertAlmostEqual(out["eyes"], 0.5)
        self.assertAlmostEqual(out["k_eyes"], 0.25)
        self.assertEqual((out["eye1_student"], out["eye1_teacher"]), (0.5, 1.0))
        self.assertTrue(out["k_nose"] != out["k_nose"])  # nan


if __name__ == "__main__":
    unittest.main()
