"""element_source, the noun phrases sent to SAM3, and duplicate suppression."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_targets import (
    ELEMENT_SOURCES,
    WEIGHT_SOURCES,
    load_noun_phrase_rules,
    noun_phrase,
    resolve_targets,
    resolve_weights,
)
from element_weight_table import load_weight_table


class Component:
    def __init__(self, name, weight=0.0):
        self.name = name
        self.weight = weight


RULES = load_noun_phrase_rules()


class NounPhraseTests(unittest.TestCase):
    def test_identifiers_become_short_phrases(self):
        self.assertEqual(noun_phrase("ears", "rabbit", RULES), "rabbit ears")
        self.assertEqual(
            noun_phrase("attic_window", "house", RULES), "house attic window"
        )
        self.assertEqual(
            noun_phrase("sound_hole", "guitar", RULES), "guitar sound hole"
        )

    def test_the_class_prefix_can_be_switched_off(self):
        self.assertEqual(
            noun_phrase("ears", "rabbit", RULES, prepend_class=False), "ears"
        )

    def test_the_class_name_is_never_repeated(self):
        self.assertEqual(noun_phrase("body", "fish", RULES), "fish body")
        self.assertEqual(noun_phrase("fish body", "fish", RULES), "fish body")

    def test_context_elements_skip_the_class_prefix(self):
        self.assertEqual(noun_phrase("ground", "flower", RULES), "ground")
        self.assertEqual(noun_phrase("water_environment", "fish", RULES), "water")

    def test_every_committed_element_stays_within_the_word_limit(self):
        limit = RULES["max_words"]
        for class_name in RULES["class_phrase"]:
            table = load_weight_table(class_name)
            for element_id in table["elements"]:
                with self.subTest(class_name, element=element_id):
                    phrase = noun_phrase(element_id, class_name, RULES)
                    self.assertLessEqual(len(phrase.split()), limit, phrase)
                    self.assertEqual(phrase, phrase.strip().lower())

    def test_a_long_identifier_is_trimmed_but_keeps_the_class(self):
        rules = dict(RULES, max_words=3)
        phrase = noun_phrase("horizontal_stabilizers", "airplane", rules)
        self.assertLessEqual(len(phrase.split()), 3)
        self.assertTrue(phrase.startswith("airplane"))


class DuplicateSuppressionTests(unittest.TestCase):
    def test_the_three_spellings_of_one_part_collapse(self):
        targets = resolve_targets(
            "rabbit", "all",
            qwen_components=[
                Component("ears"),
                Component("rabbit ears"),
                Component("the rabbit's ears"),
            ],
        )
        ears = [t for t in targets if t["element_id"] == "ears"]
        self.assertEqual(len(ears), 1)
        self.assertEqual(ears[0]["source"], "both")
        phrases = [t["noun_phrase"] for t in targets]
        self.assertEqual(len(phrases), len(set(phrases)))

    def test_no_element_is_sent_twice_for_any_class(self):
        for class_name in RULES["class_phrase"]:
            with self.subTest(class_name):
                targets = resolve_targets(class_name, "all")
                ids = [t["element_id"] for t in targets]
                phrases = [t["noun_phrase"] for t in targets]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(len(phrases), len(set(phrases)))

    def test_a_synonym_of_a_table_element_is_merged(self):
        targets = resolve_targets(
            "guitar", "all", qwen_components=[Component("soundhole")]
        )
        hole = [t for t in targets if t["element_id"] == "sound_hole"]
        self.assertEqual(len(hole), 1)
        self.assertEqual(hole[0]["source"], "both")


class ElementSourceTests(unittest.TestCase):
    QWEN = [Component("ears"), Component("carrot"), Component("collar")]

    def test_vlm_filtered_keeps_only_what_the_model_listed(self):
        targets = resolve_targets("rabbit", "vlm_filtered", qwen_components=self.QWEN)
        self.assertEqual(
            [t["element_id"] for t in targets], ["ears", "carrot", "collar"]
        )

    def test_commonsense_takes_the_whole_included_table(self):
        table = load_weight_table("rabbit")
        expected = [
            name for name, entry in table["elements"].items() if entry["include"]
        ]
        targets = resolve_targets("rabbit", "commonsense", qwen_components=self.QWEN)
        self.assertEqual([t["element_id"] for t in targets], expected)

    def test_all_adds_image_specific_parts_without_removing_any(self):
        targets = resolve_targets("rabbit", "all", qwen_components=self.QWEN)
        ids = [t["element_id"] for t in targets]
        self.assertIn("collar", ids)
        self.assertIn("ears", ids)
        by_id = {t["element_id"]: t for t in targets}
        self.assertEqual(by_id["collar"]["source"], "qwen")
        self.assertEqual(by_id["ears"]["source"], "both")
        self.assertEqual(by_id["head"]["source"], "commonsense")

    def test_an_excluded_table_element_stays_out_even_if_the_model_names_it(self):
        targets = resolve_targets("rabbit", "all", qwen_components=self.QWEN)
        self.assertNotIn("carrot", [t["element_id"] for t in targets])

    def test_body_reaches_the_segmenter_under_all(self):
        """The VLM parser bans body outright; the table route must not."""
        for class_name in ("teapot", "guitar", "fish", "rabbit"):
            with self.subTest(class_name):
                targets = resolve_targets(class_name, "all")
                self.assertIn("body", [t["element_id"] for t in targets])

    def test_an_unknown_source_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_targets("rabbit", "vlm_only")

    def test_the_sources_are_declared(self):
        self.assertEqual(
            set(ELEMENT_SOURCES), {"vlm_filtered", "all", "commonsense"}
        )


class WeightSourceTests(unittest.TestCase):
    TARGETS = [
        {"element_id": "ears", "weight": 30},
        {"element_id": "body", "weight": 10},
    ]

    def test_table_weights_are_renormalised_over_the_retained_set(self):
        weights = resolve_weights(self.TARGETS, "table")
        self.assertAlmostEqual(weights["ears"], 0.75)
        self.assertAlmostEqual(weights["body"], 0.25)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_vlm_weights_are_used_when_asked_for(self):
        weights = resolve_weights(
            self.TARGETS, "vlm", {"ears": 0.2, "body": 0.6}
        )
        self.assertAlmostEqual(weights["ears"], 0.25)
        self.assertAlmostEqual(weights["body"], 0.75)

    def test_missing_weights_fall_back_to_a_flat_split(self):
        weights = resolve_weights(self.TARGETS, "vlm", {})
        self.assertAlmostEqual(weights["ears"], 0.5)
        self.assertAlmostEqual(weights["body"], 0.5)

    def test_an_unknown_source_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_weights(self.TARGETS, "commonsense")
        self.assertEqual(set(WEIGHT_SOURCES), {"vlm", "table"})


if __name__ == "__main__":
    unittest.main()
