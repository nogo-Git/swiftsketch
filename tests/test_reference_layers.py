import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
from semantic_reference_cache import ReferenceCache, compute_reference_key
from losses.geo_loss import build_reference


class ReferenceLayerTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((16, 16), dtype=bool)
        self.b = np.zeros((16, 16), dtype=bool)
        self.a[2:8, 2:8] = True
        self.b[5:11, 5:11] = True
        self.layers = [(self.a, 1.0), (self.b, 3.0)]

    def test_baseline_and_overlapping_weights(self):
        ref = build_reference(self.layers, (16, 16), min_len=1, device="cpu")
        self.assertEqual(tuple(ref["edge_pts"].shape), (38, 2))
        self.assertEqual(set(ref["edge_w"].tolist()), {1.0, 3.0})
        weighted = {tuple(point): weight for point, weight in
                    zip(ref["edge_pts"].tolist(), ref["edge_w"].tolist())}
        self.assertEqual(weighted[(7, 5)], 3.0)
        self.assertEqual(weighted[(5, 7)], 3.0)
        self.assertEqual(weighted[(2, 2)], 1.0)

    def test_zero_weight_layer_is_bitwise_inert(self):
        a = build_reference([(self.a, 3.0)], (16, 16), min_len=1, device="cpu")
        b = build_reference([(self.a, 3.0), (self.b, 0.0)], (16, 16), min_len=1, device="cpu")
        for key in ("edge_pts", "edge_w", "D_E", "e_hat"):
            self.assertTrue(torch.equal(a[key], b[key]), key)
        np.testing.assert_array_equal(a["edge_mask"], b["edge_mask"])

    def test_every_geometry_dependency_changes_key(self):
        baseline = compute_reference_key(self.layers, (16, 16))
        variants = [dict(min_len=16), dict(blur=2), dict(rho=3),
                    dict(layer_types=["outline", "teed"])]
        for settings in variants:
            self.assertNotEqual(baseline, compute_reference_key(self.layers, (16, 16), **settings))
        self.assertNotEqual(baseline, compute_reference_key(self.layers, (32, 32)))
        self.assertNotEqual(baseline, compute_reference_key([(self.a, 1), (self.b, 2)], (16, 16)))
        shifted = np.roll(self.b, 1, axis=0)
        self.assertNotEqual(baseline, compute_reference_key([(self.a, 1), (shifted, 3)], (16, 16)))
        self.assertEqual(baseline, compute_reference_key([(self.a.copy(), 1), (self.b.copy(), 3)], (16, 16)))

    def test_legacy_is_preserved_but_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ReferenceCache(directory, "semantic")
            cache.save_parts({"vlm_parts": []})
            cache.save_masks({"outline": self.a})
            ref = build_reference(self.layers, (16, 16), min_len=1, device="cpu")
            cache.save_reference(ref)
            legacy = cache.reference_path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()) as output:
                cache.set_reference_key(compute_reference_key(self.layers, (16, 16)))
            self.assertIn("ignoring legacy", output.getvalue())
            self.assertFalse(cache.reference_ready)
            self.assertTrue(cache.semantic_ready)
            cache.save_reference(ref)
            self.assertTrue(cache.reference_ready)
            self.assertEqual((cache.entry_dir / "reference.npz").read_bytes(), legacy)
            loaded = cache.load_reference("cpu")
            self.assertTrue(torch.equal(ref["edge_w"], loaded["edge_w"]))
            cache.set_reference_key(compute_reference_key(self.layers, (16, 16), blur=2))
            self.assertFalse(cache.reference_ready)
            self.assertTrue(cache.semantic_ready)


if __name__ == "__main__":
    unittest.main()
