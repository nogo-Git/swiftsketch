import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_element_sets import compare_sample, load_visibility, representation_counts
from element_analysis_common import detail_key, discover_runs
from element_vocab import ElementVocabulary


class ElementMeasurementTests(unittest.TestCase):
    def test_visibility_dedup_prefers_normal_and_counts_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method, score in (("normal", 0.5), ("semantic", 1.0)):
                for strokes in (16, 24, 32):
                    path = root / method / "details" / f"rabbit_2_{strokes}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"class_name": "rabbit",
                        "reference_image": "/inputs/rabbit_2/input.png",
                        "reference_visibility": {"ears": score}}))
            with self.assertWarns(UserWarning):
                selected, audit = load_visibility(root)
            self.assertEqual(selected, {("rabbit", "rabbit_2"): {"ears": 0.5}})
            self.assertEqual(audit["visibility_detail_count"], 6)
            self.assertEqual(audit["visibility_conflicting_details"], 3)
            self.assertEqual(audit["visibility_conflicting_images"], 1)

    def test_partial_visibility_sam_drops_and_optional_elements(self):
        parts = {"vlm_parts": [{"name": "ear"}], "parts": [], "sam_dropped_parts": ["ear"]}
        b = [{"name": "ears"}, {"name": "whiskers", "optional": True}]
        visibility = {"ears": 0.5, "whiskers": 1.0}
        rows = compare_sample("rabbit", "rabbit_2", parts, b, visibility, ElementVocabulary())
        self.assertEqual(rows[0]["bucket"], "A_and_Bvis")
        self.assertEqual(rows[0]["sam_dropped"], 1)
        self.assertEqual(rows[0]["in_A_kept"], 0)
        self.assertEqual(rows[1]["optional"], 1)
        self.assertEqual(rows[1]["bucket"], "Bvis_not_A")
        strict = compare_sample("rabbit", "rabbit_2", parts, b, visibility, ElementVocabulary(), 1.0)
        self.assertEqual(strict[0]["bucket"], "A_not_Bvis")

    def test_image_join_deduplicates_budgets_and_rejects_conflicting_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n in (16, 24):
                p = root / "house/house_15" / str(n) / "meta.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"input_image_path": "/SDXL_samples/house/house_15.npz", "cache_hash": "same"}))
            runs = discover_runs(root)
            self.assertEqual(len(runs), 1)
            self.assertEqual(len(runs[("house", "house_15")]["run_dirs"]), 2)
            p.write_text(json.dumps({"input_image_path": "/SDXL_samples/house/house_15.npz", "cache_hash": "different"}))
            with self.assertRaises(ValueError):
                discover_runs(root)

    def test_detail_paths_and_representation_denominator(self):
        detail = {"class_name": "house", "reference_image": "/samples/house/house_15_teed.png",
                  "sketch_representation": {"attic_window": 0.5}}
        self.assertEqual(detail_key(detail), ("house", "house_15"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Evaluator output layouts are not all named 'details'.
            for i, score in enumerate((0.0, 0.5, 1.0)):
                p = root / "outputs_eval_example" / "arbitrary" / f"{i}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                detail["sketch_representation"]["attic_window"] = score
                p.write_text(json.dumps(detail))
            counts, total, roots = representation_counts(root)
            self.assertEqual((total, roots), (3, 1))
            self.assertEqual(counts[("house", "attic_window")], {"n": 3, "represented": 2})


if __name__ == "__main__":
    unittest.main()
