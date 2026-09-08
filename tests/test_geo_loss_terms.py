import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
from losses.geo_loss import GeoLoss, build_reference
from optimization_diagnostics import DisplacementTracker, term_gradient_norms


class GeoLossTermsTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 4:28] = True
        self.ref = build_reference([(mask, 3.0)], (32, 32), min_len=1, device="cpu")
        self.criterion = GeoLoss(self.ref, T=20, M=4, w_tan=0.3, cov_subsample=8)
        self.points = torch.tensor([[[6., 6.], [8., 9.], [12., 14.], [20., 22.]]], requires_grad=True)
        self.initial = self.points.detach().clone() - 0.5

    def test_optional_terms_preserve_pair_logs_gradient_and_rng(self):
        torch.manual_seed(7)
        state = torch.get_rng_state()
        total, logs = self.criterion(self.points, 12, self.initial)
        expected_state = torch.get_rng_state()
        gradient = torch.autograd.grad(total, self.points)[0]
        torch.set_rng_state(state)
        other, other_logs, terms = self.criterion(self.points, 12, self.initial, return_terms=True)
        self.assertTrue(torch.equal(total, other))
        self.assertEqual(logs, other_logs)
        self.assertEqual(set(logs), {"tau", "w_geo", "w_anc", "pos", "cov", "tan", "anc", "total"})
        for key, tensor in terms.items():
            self.assertEqual(float(tensor.detach()), logs[key])
        self.assertTrue(torch.equal(expected_state, torch.get_rng_state()))
        probes = term_gradient_norms([self.points], terms, self.criterion, other_logs)
        self.assertGreater(probes["g_pos"], 0)
        expected_anc = math.exp(-(0.6 - 0.3) / 0.1) * 10 / self.points.numel()
        self.assertAlmostEqual(probes["g_anc"], expected_anc * math.sqrt(self.points.numel()), places=6)
        self.assertIsNone(self.points.grad)
        self.assertTrue(torch.equal(torch.autograd.grad(other, self.points)[0], gradient))
        self.assertTrue(torch.equal(expected_state, torch.get_rng_state()))

    def test_adam_updates_are_identical_with_diagnostics_enabled(self):
        def run(probes):
            torch.manual_seed(17)
            random.seed(17)
            np.random.seed(17)
            points = self.points.detach().clone().requires_grad_()
            optimizer = torch.optim.Adam([points], lr=0.8, betas=(0.9, 0.9), eps=1e-6)
            tracker = DisplacementTracker([points], 32)
            for step in range(5):
                optimizer.zero_grad()
                result = self.criterion(points, step, self.initial, return_terms=probes)
                if probes:
                    state = torch.get_rng_state()
                    numpy_state, python_state = np.random.get_state(), random.getstate()
                    term_gradient_norms([points], result[2], self.criterion, result[1])
                    tracker.record([points])
                    torch.set_rng_state(state)
                    np.random.set_state(numpy_state)
                    random.setstate(python_state)
                result[0].backward()
                optimizer.step()
            return points.detach(), torch.rand(3), np.random.rand(), random.random()
        disabled, enabled = run(False), run(True)
        for a, b in zip(disabled[:2], enabled[:2]):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(disabled[2:], enabled[2:])

    def test_displacement_is_incremental_and_scaled_to_512(self):
        point = torch.zeros((4, 2), requires_grad=True)
        tracker = DisplacementTracker([point], 256)
        self.assertEqual(tracker.record([point])["disp_all"], 0)
        with torch.no_grad():
            point[:, 0] += 3
            point[:, 1] += 4
        result = tracker.record([point])
        self.assertEqual(result["disp_all"], 10)
        self.assertEqual(result["disp_surface"], 10)
        self.assertEqual(result["disp_interior"], "")
        self.assertEqual(tracker.record([point])["disp_all"], 0)


if __name__ == "__main__":
    unittest.main()
