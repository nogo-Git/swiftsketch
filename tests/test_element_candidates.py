import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_candidates import annotate_parts, resolve_candidate_parts


class ElementCandidateTests(unittest.TestCase):
    def _fixtures(self, root):
        elements = Path(root) / "elements.json"
        elements.write_text(json.dumps({
            "rabbit": {
                "elements": [
                    {"name": "ears"},
                    {"name": "body"},
                    {"name": "whiskers"},
                ]
            }
        }), encoding="utf-8")
        visibility = Path(root) / "visibility.json"
        visibility.write_text(json.dumps({
            "class_name": "rabbit",
            "reference_image": "/inputs/rabbit/rabbit_3.png",
            "reference_visibility": {
                "ears": 1.0,
                "body": 1.0,
                "whiskers": 0.0,
            },
        }), encoding="utf-8")
        return elements, visibility

    def test_none_does_not_read_external_files(self):
        result = resolve_candidate_parts(
            "none", "visible", "rabbit", "/inputs/rabbit_3.npz",
            "/missing/elements.json", "/missing/visibility",
        )
        self.assertIsNone(result)

    def test_visible_and_all_filters_preserve_database_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            elements, visibility = self._fixtures(temp_dir)
            visible = resolve_candidate_parts(
                "commonsketch", "visible", "rabbit",
                "/inputs/rabbit_3.npz", elements, visibility,
            )
            all_parts = resolve_candidate_parts(
                "commonsketch", "all", "rabbit",
                "/inputs/rabbit_3.npz", elements, visibility,
            )
        self.assertEqual(visible, ["ears", "body"])
        self.assertEqual(all_parts, ["ears", "body", "whiskers"])

    def test_candidate_annotation_normalizes_requested_variants(self):
        parts = [
            {"name": "ears", "phrase": "ear", "count": 2, "weight": 0.4},
            {"name": "rabbit ears", "phrase": "ear", "count": 2, "weight": 0.3},
            {"name": "the rabbit's ears", "phrase": "ear", "count": 2, "weight": 0.2},
            {"name": "muzzle", "phrase": "muzzle", "count": 1, "weight": 0.1},
        ]
        annotated = annotate_parts(parts, ["ears"], "rabbit")
        self.assertEqual(
            [part["matched_candidate"] for part in annotated],
            ["ears", "ears", "ears", None],
        )
        self.assertEqual(
            [part["from_candidate"] for part in annotated],
            [True, True, True, False],
        )


if __name__ == "__main__":
    unittest.main()
