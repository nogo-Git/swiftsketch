import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stroke_index_parts as sip  # noqa: E402


class TestStrokeIndexParts(unittest.TestCase):
    def test_category(self):
        self.assertEqual(sip.category("eye", True), "eyes")
        self.assertEqual(sip.category("nose", True), "nose")
        self.assertEqual(sip.category("head", True), "outline")
        self.assertEqual(sip.category("head", False), "head")
        self.assertEqual(sip.category("other", False), "other")

    def test_on_outline(self):
        dist = np.full((10, 10), 9.0)
        dist[:, 0] = 0
        self.assertTrue(sip.on_outline(np.array([[0.5, y] for y in range(5)]), dist, (10, 10)))
        self.assertFalse(sip.on_outline(np.array([[8.0, y] for y in range(5)]), dist, (10, 10)))

    def test_entropy_and_slots(self):
        self.assertEqual(sip.entropy(Counter({"a": 4})), 0.0)
        self.assertAlmostEqual(sip.entropy(Counter({"a": 2, "b": 2})), 1.0)
        rows = [{"set": "train", "method": "teacher_V2", "class": "cat", "n": 16, "k": 0, "category": c}
                for c in ("eyes", "eyes", "eyes", "other")]
        (s,) = sip.slot_rows(sip.slot_table(rows))
        self.assertEqual((s["top"], s["top_share"], s["share_other"]), ("eyes", 0.75, 0.25))

    def test_focus_spread(self):
        rows = [{"set": "train", "method": "t", "class": "cat", "n": 16, "k": k, "category": "eyes"}
                for k in (0, 0, 0, 0)]
        self.assertEqual(sip.focus_spread(rows, "train", "t", "cat", 16, "eyes"), (4, 1, 1.0, 0.0))
        self.assertEqual(sip.focus_spread(rows, "train", "t", "cat", 16, "nose")[:2], (0, 0))


if __name__ == "__main__":
    unittest.main()
