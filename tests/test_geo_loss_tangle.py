import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from losses.geo_loss import GeoLoss, build_reference  # noqa: E402
from losses.geo_loss_tangle import (GeoLossTangle, angle_bin, assign_strokes, element_instances,  # noqa: E402
                                    inner_contour, left_tangent, outward_normal)


def two_legs(size=128):
    """Foreground: a body bar on top and two legs; element 'legs' = the two legs."""
    fg = np.zeros((size, size), bool)
    fg[20:50, 20:108] = True
    legs = np.zeros((size, size), bool)
    legs[50:110, 25:45] = True
    legs[50:110, 83:103] = True
    fg |= legs
    return fg, legs


def stroke(p0, p3):
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    return np.stack([p0, p0 + (p3 - p0) / 3, p0 + 2 * (p3 - p0) / 3, p3])


class OrientationTest(unittest.TestCase):
    def test_part_is_on_the_left(self):
        fg, legs = two_legs()
        for mask in (fg, legs):
            t = left_tangent(outward_normal(mask))
            ys, xs = np.nonzero(inner_contour(mask))
            # left of travel in image coordinates (y down) is (t_y, -t_x)
            lx, ly = t[ys, xs, 1], -t[ys, xs, 0]
            px = np.clip(np.rint(xs + 3 * lx).astype(int), 0, mask.shape[1] - 1)
            py = np.clip(np.rint(ys + 3 * ly).astype(int), 0, mask.shape[0] - 1)
            self.assertGreater(mask[py, px].mean(), 0.97)

    def test_angle_bin_numpy_and_torch_agree(self):
        ang = np.linspace(-np.pi, np.pi, 50, endpoint=False) + 0.01
        dx, dy = np.cos(ang), np.sin(ang)
        a = angle_bin(dx, dy)
        b = angle_bin(torch.tensor(dx), torch.tensor(dy)).numpy()
        np.testing.assert_array_equal(a, b)
        self.assertEqual(set(a.tolist()), set(range(8)))


class CoverageVariantsTest(unittest.TestCase):
    def setUp(self):
        self.fg, self.legs = two_legs()
        self.ref = build_reference([(self.legs, 1.0), (self.fg, 3.0)], size=self.fg.shape, device="cpu")
        self.masks = {"outline": self.fg.astype(np.uint8), "legs": self.legs.astype(np.uint8)}
        # stroke 0 on the left leg's inner edge, stroke 1 on the outline (top)
        self.P = torch.tensor(np.stack([stroke((44, 60), (44, 100)), stroke((30, 20), (100, 20))]),
                              dtype=torch.float32)
        self.ctx = dict(part_masks=self.masks, stroke_parts=["legs", "outline"],
                        p0=self.P[:, 0].numpy())

    def kw(self):
        return dict(T=100, cov_subsample=0, w_anchor=0.0)

    def test_v2_mode_is_the_parent(self):
        a = GeoLoss(self.ref, **self.kw())(self.P.clone().requires_grad_(), step=3)
        b = GeoLossTangle(self.ref, cov_mode="v2", **self.kw())(self.P.clone().requires_grad_(), step=3)
        self.assertEqual(float(a[0]), float(b[0]))
        self.assertEqual(a[1], b[1])

    def test_assignment_picks_the_nearest_instance(self):
        inst = element_instances(self.masks)
        self.assertEqual(len(inst), 2)
        k = assign_strokes(inst, ["legs", "outline"], self.P[:, 0].numpy())
        self.assertEqual(k[1], -1)
        self.assertTrue(inst[k[0]]["comp"][80, 30])  # the left leg

    def test_inst_mode_right_leg_does_not_pull_the_left_stroke(self):
        loss = GeoLossTangle(self.ref, cov_mode="inst", context=self.ctx, **self.kw())
        self.assertEqual(loss.info["q_dropped"], int(loss.info["q_total"] - loss.info["q_kept"]))
        # the right leg has no stroke -> its element-only pixels are dropped
        self.assertGreater(loss.info["q_dropped"], 0)
        pts = loss.cov_pts.numpy().astype(int)
        allow = loss.cov_allow.numpy()

        def row(x, y):
            hit = np.nonzero((pts[:, 0] == x) & (pts[:, 1] == y))[0]
            return None if len(hit) == 0 else allow[hit[0]]

        # top edge of the left leg (inside the foreground): only the left-leg stroke
        np.testing.assert_array_equal(row(35, 50), [True, False])
        # top edge of the right leg (no stroke there): left out of the term
        self.assertIsNone(row(92, 50))
        # outline pixel (outer side of the right leg): every stroke
        np.testing.assert_array_equal(row(102, 80), [True, True])
        P = self.P.clone().requires_grad_()
        loss(P, step=0)[0].backward()
        self.assertTrue(torch.isfinite(P.grad).all())

    def test_orient_mode_caps_unmatched_pixels(self):
        loss = GeoLossTangle(self.ref, cov_mode="orient", context=self.ctx, **self.kw())
        self.assertGreaterEqual(loss.info["q_pairs"], loss.info["q_total"])
        P = self.P.clone().requires_grad_()
        total, logs = loss(P, step=0)
        total.backward()
        self.assertTrue(torch.isfinite(P.grad).all())
        self.assertTrue(np.isfinite(logs["cov"]))


if __name__ == "__main__":
    unittest.main()
