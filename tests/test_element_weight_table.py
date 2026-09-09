"""Task 1: the committed class weight tables and the parsing that drafts them."""

import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_candidates import (
    DEFAULT_COMMONSKETCH_ELEMENTS,
    load_commonsense_elements,
)
from element_weight_table import (
    CATEGORIES,
    DEFAULT_WEIGHT_ROOT,
    WEIGHT_TOTAL,
    ZERO_WEIGHT_CATEGORIES,
    build_weight_prompt,
    included_elements,
    largest_remainder,
    load_weight_table,
    parse_weight_table,
    validate_table,
    weight_table_path,
)

CLASSES = (
    "airplane", "bicycle", "elephant", "fish", "flower",
    "guitar", "horse", "house", "rabbit", "teapot",
)


class CommittedWeightTableTests(unittest.TestCase):
    """Acceptance criteria of Task 1, read off the committed JSON."""

    def test_every_class_has_a_reviewed_table_summing_to_100(self):
        for class_name in CLASSES:
            with self.subTest(class_name):
                path = weight_table_path(class_name)
                self.assertTrue(path.is_file(), f"missing {path}")
                table = load_weight_table(class_name)
                self.assertEqual(table["class"], class_name)
                self.assertTrue(table["reviewed"], "table is not hand reviewed")
                weights = [
                    entry["weight"] for entry in table["elements"].values()
                ]
                self.assertEqual(sum(weights), WEIGHT_TOTAL)

    def test_categories_and_include_flags_are_consistent(self):
        for class_name in CLASSES:
            with self.subTest(class_name):
                table = load_weight_table(class_name)
                for name, entry in table["elements"].items():
                    self.assertIn(entry["category"], CATEGORIES, name)
                    self.assertIsInstance(entry["include"], bool)
                    if entry["category"] in ZERO_WEIGHT_CATEGORIES:
                        self.assertEqual(entry["weight"], 0, name)
                        self.assertFalse(entry["include"], name)

    def test_tables_cover_the_commonsketch_lists_exactly(self):
        if not Path(DEFAULT_COMMONSKETCH_ELEMENTS).is_file():
            self.skipTest("CommonSketch metadata is not available on this host")
        for class_name in CLASSES:
            with self.subTest(class_name):
                elements = load_commonsense_elements(
                    DEFAULT_COMMONSKETCH_ELEMENTS, class_name
                )
                table = load_weight_table(class_name)
                self.assertEqual(list(table["elements"]), elements)
                self.assertEqual(validate_table(table, elements), [])

    def test_context_elements_are_labelled_and_excluded(self):
        expected = {
            "rabbit": {"carrot"},
            "flower": {"ground"},
            "fish": {"water_environment"},
        }
        for class_name, names in expected.items():
            with self.subTest(class_name):
                entries = load_weight_table(class_name)["elements"]
                found = {
                    name for name, entry in entries.items()
                    if entry["category"] == "context"
                }
                self.assertEqual(found, names)
                for name in names:
                    self.assertEqual(entries[name]["weight"], 0)
                    self.assertFalse(entries[name]["include"])

    def test_motion_lines_stay_a_drawing_convention(self):
        entry = load_weight_table("rabbit")["elements"]["hopping_motion"]
        self.assertEqual(entry["category"], "convention")

    def test_eyes_keep_the_weight_the_model_assigned(self):
        for class_name in ("rabbit", "horse"):
            with self.subTest(class_name):
                entry = load_weight_table(class_name)["elements"]["eyes"]
                self.assertEqual(entry["weight"], int(entry["raw_weight"]))

    def test_included_elements_drops_only_excluded_entries(self):
        table = load_weight_table("rabbit")
        included = included_elements(table)
        self.assertIn("ears", included)
        for name in ("whiskers", "fur", "hopping_motion", "carrot"):
            self.assertNotIn(name, included)


class LargestRemainderTests(unittest.TestCase):
    def test_allocation_always_hits_the_total(self):
        rng = random.Random(0)
        for _ in range(500):
            size = rng.randint(1, 20)
            weights = [rng.random() * rng.choice([1, 10, 1000]) for _ in range(size)]
            total = rng.randint(0, 500)
            allocation = largest_remainder(weights, total)
            self.assertEqual(sum(allocation), total)
            self.assertEqual(len(allocation), size)
            self.assertTrue(all(value >= 0 for value in allocation))

    def test_integers_already_summing_to_the_total_are_unchanged(self):
        weights = [30, 20, 15, 25, 10]
        self.assertEqual(largest_remainder(weights), weights)

    def test_zero_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            largest_remainder([0, 0], 100)


class ParseWeightTableTests(unittest.TestCase):
    ELEMENTS = ["head", "ears", "body", "whiskers", "carrot"]

    def _parse(self, payload):
        return parse_weight_table(json.dumps(payload), self.ELEMENTS, "rabbit")

    def test_parses_and_rebalances_a_well_formed_answer(self):
        entries, problems = self._parse({"elements": [
            {"id": "head", "category": "region", "weight": 40},
            {"id": "ears", "category": "part", "weight": 40},
            {"id": "body", "category": "region", "weight": 20},
            {"id": "whiskers", "category": "convention", "weight": 0},
            {"id": "carrot", "category": "context", "weight": 0},
        ]})
        self.assertEqual(problems, [])
        self.assertEqual([entry["id"] for entry in entries], self.ELEMENTS)
        self.assertEqual(sum(entry["weight"] for entry in entries), WEIGHT_TOTAL)

    def test_weights_that_miss_100_are_rebalanced_and_reported(self):
        entries, problems = self._parse({"elements": [
            {"id": "head", "category": "region", "weight": 60},
            {"id": "ears", "category": "part", "weight": 60},
            {"id": "body", "category": "region", "weight": 30},
            {"id": "whiskers", "category": "convention", "weight": 0},
            {"id": "carrot", "category": "context", "weight": 0},
        ]})
        self.assertEqual(sum(entry["weight"] for entry in entries), WEIGHT_TOTAL)
        self.assertTrue(any("150" in problem for problem in problems))

    def test_missing_elements_are_filled_and_reported(self):
        entries, problems = self._parse({"elements": [
            {"id": "ears", "category": "part", "weight": 60},
            {"id": "body", "category": "region", "weight": 40},
        ]})
        by_id = {entry["id"]: entry for entry in entries}
        self.assertEqual(by_id["head"]["weight"], 0)
        self.assertEqual(by_id["whiskers"]["weight"], 0)
        self.assertEqual(by_id["carrot"]["weight"], 0)
        self.assertTrue(any("head" in problem for problem in problems))
        self.assertEqual(sum(entry["weight"] for entry in entries), WEIGHT_TOTAL)

    def test_context_weight_is_zeroed_and_reported(self):
        entries, problems = self._parse({"elements": [
            {"id": "head", "category": "region", "weight": 30},
            {"id": "ears", "category": "part", "weight": 30},
            {"id": "body", "category": "region", "weight": 20},
            {"id": "whiskers", "category": "convention", "weight": 0},
            {"id": "carrot", "category": "context", "weight": 20},
        ]})
        by_id = {entry["id"]: entry for entry in entries}
        self.assertEqual(by_id["carrot"]["weight"], 0)
        self.assertEqual(by_id["carrot"]["raw_weight"], 20.0)
        self.assertTrue(any("carrot" in problem for problem in problems))
        self.assertEqual(sum(entry["weight"] for entry in entries), WEIGHT_TOTAL)

    def test_convention_weight_is_zeroed_and_reported(self):
        entries, problems = self._parse({"elements": [
            {"id": "head", "category": "region", "weight": 30},
            {"id": "ears", "category": "part", "weight": 30},
            {"id": "body", "category": "region", "weight": 20},
            {"id": "whiskers", "category": "convention", "weight": 20},
            {"id": "carrot", "category": "context", "weight": 0},
        ]})
        by_id = {entry["id"]: entry for entry in entries}
        self.assertEqual(by_id["whiskers"]["weight"], 0)
        self.assertEqual(by_id["whiskers"]["raw_weight"], 20.0)
        self.assertTrue(any("whiskers" in problem for problem in problems))
        self.assertEqual(sum(entry["weight"] for entry in entries), WEIGHT_TOTAL)

    def test_plural_and_possessive_ids_match_the_canonical_element(self):
        entries, problems = parse_weight_table(
            json.dumps({"elements": [
                {"id": "the rabbit's ears", "category": "part", "weight": 100},
            ]}),
            ["ears"],
            "rabbit",
        )
        self.assertEqual(entries[0]["id"], "ears")
        self.assertEqual(entries[0]["weight"], WEIGHT_TOTAL)
        self.assertEqual(problems, [])

    def test_unknown_elements_are_dropped_and_reported(self):
        entries, problems = self._parse({"elements": [
            {"id": "head", "category": "region", "weight": 50},
            {"id": "ears", "category": "part", "weight": 30},
            {"id": "body", "category": "region", "weight": 20},
            {"id": "whiskers", "category": "convention", "weight": 0},
            {"id": "carrot", "category": "context", "weight": 0},
            {"id": "propeller", "category": "part", "weight": 10},
        ]})
        self.assertEqual([entry["id"] for entry in entries], self.ELEMENTS)
        self.assertTrue(any("propeller" in problem for problem in problems))

    def test_fenced_json_and_a_bare_array_are_accepted(self):
        text = (
            '```json\n[{"id": "head", "category": "region", "weight": 100}]\n```'
        )
        entries, _ = parse_weight_table(text, ["head"], "rabbit")
        self.assertEqual(entries[0]["weight"], WEIGHT_TOTAL)


class WeightPromptTests(unittest.TestCase):
    def test_prompt_names_the_class_and_every_element(self):
        prompt = build_weight_prompt("rabbit", ["head", "ears", "whiskers"])
        self.assertIn('"rabbit"', prompt)
        for name in ("head", "ears", "whiskers"):
            self.assertIn(name, prompt)
        self.assertIn("sum to EXACTLY 100", prompt)
        for category in ("part", "region", "pattern", "convention", "context"):
            self.assertIn(f'"{category}"', prompt)

    def test_empty_element_list_is_rejected(self):
        with self.assertRaises(ValueError):
            build_weight_prompt("rabbit", [])


class ValidateTableTests(unittest.TestCase):
    def _table(self, elements):
        return {"class": "x", "reviewed": True, "elements": elements}

    def test_reports_a_wrong_total(self):
        table = self._table({
            "a": {"category": "part", "weight": 50, "include": True},
        })
        self.assertTrue(any("sum" in problem for problem in validate_table(table)))

    def test_reports_a_weighted_convention(self):
        table = self._table({
            "a": {"category": "part", "weight": 90, "include": True},
            "b": {"category": "convention", "weight": 10, "include": False},
        })
        self.assertTrue(any("weight 0" in problem for problem in validate_table(table)))

    def test_reports_a_weighted_context_element(self):
        table = self._table({
            "a": {"category": "part", "weight": 90, "include": True},
            "b": {"category": "context", "weight": 10, "include": False},
        })
        self.assertTrue(any("weight 0" in problem for problem in validate_table(table)))

    def test_accepts_a_zero_weight_context_element(self):
        table = self._table({
            "a": {"category": "part", "weight": 100, "include": True},
            "b": {"category": "context", "weight": 0, "include": False},
        })
        self.assertEqual(validate_table(table), [])

    def test_reports_elements_outside_the_class_list(self):
        table = self._table({
            "a": {"category": "part", "weight": 100, "include": True},
        })
        problems = validate_table(table, ["a", "b"])
        self.assertTrue(any("missing" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
