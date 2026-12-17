import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import guide_interval as gi  # noqa: E402


class TestGuideInterval(unittest.TestCase):
    def test_unguided(self):
        steps = range(49, -1, -1)
        self.assertEqual(sum(gi.unguided("g2.5", t) for t in steps), 0)
        self.assertEqual(sum(gi.unguided("g1.0", t) for t in steps), 50)
        self.assertEqual([t for t in steps if gi.unguided("early25", t)], list(range(49, 24, -1)))
        self.assertEqual([t for t in steps if gi.unguided("early10", t)], list(range(49, 39, -1)))

    def test_kinds(self):
        k = gi.kinds()
        self.assertIn(("early10", "F1"), k)
        self.assertIn(("g2.5", "pred_t49"), k)
        self.assertEqual(len(k), len(gi.CONFIGS) * (len(gi.FINAL) + len(gi.RECORD)))


if __name__ == "__main__":
    unittest.main()
