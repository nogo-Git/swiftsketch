from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
from element_vocab import ElementVocabulary


class ElementVocabularyTests(unittest.TestCase):
    def setUp(self):
        self.vocab = ElementVocabulary()

    def test_exact_plural_prefix_and_synonyms(self):
        examples = [
            ("SOUND-HOLE", ["sound_hole"], "guitar", ("sound_hole", "exact")),
            ("ears", ["ear"], "rabbit", ("ear", "plural")),
            ("house attic windows", ["attic_window"], "house", ("attic_window", "class_prefix")),
            ("soundhole", ["sound_hole"], "guitar", ("sound_hole", "synonym")),
            ("seat", ["saddle"], "bicycle", ("saddle", "synonym")),
            ("the rabbit's ears", ["ears"], "rabbit", ("ears", "class_prefix")),
        ]
        for value, candidates, class_name, expected in examples:
            self.assertEqual(self.vocab.match(value, candidates, class_name), expected)

    def test_no_compound_or_anatomical_guessing(self):
        self.assertEqual(self.vocab.match("window", ["attic_window"], "house"), (None, "unmatched"))
        self.assertEqual(self.vocab.match("fins", ["dorsal_fin"], "fish"), (None, "unmatched"))
        self.assertEqual(self.vocab.match("face", ["head"], "rabbit"), (None, "unmatched"))

    def test_seat_saddle_collision_preserves_distinct_b_ids(self):
        self.assertEqual(self.vocab.match("seat", ["saddle", "seat"], "bicycle"), ("seat", "exact"))


if __name__ == "__main__":
    unittest.main()
