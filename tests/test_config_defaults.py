import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
import config


class ConfigDefaultsTests(unittest.TestCase):
    def test_all_existing_defaults_are_unchanged(self):
        expected = json.loads((ROOT / "tests/fixtures/config_defaults.json").read_text())
        actual = vars(config.build_parser().parse_args([]))
        for name, value in expected.items():
            with self.subTest(argument=name):
                self.assertIn(name, actual)
                self.assertEqual(actual[name], value)
        self.assertFalse(actual["rebuild_geo_reference"])
        self.assertFalse(actual["use_caption"])
        self.assertEqual(actual["element_candidates"], "none")
        self.assertEqual(actual["candidate_filter"], "visible")

    def test_geometry_rebuild_does_not_request_semantic_rebuild(self):
        args = config.build_parser().parse_args(["--rebuild_geo_reference"])
        self.assertTrue(args.rebuild_geo_reference)
        self.assertFalse(args.rebuild_reference)


if __name__ == "__main__":
    unittest.main()
