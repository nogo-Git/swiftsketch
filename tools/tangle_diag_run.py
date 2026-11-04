"""Task 4 of the tangling check (diagnostic only, not a method change): run the V2 teacher
pipeline (ControlSketch/object_sketching_table_v2.py) unchanged, and record per step

  P        (S, 4, 2) control points before the update (P[0] = the initial placement)
  g_pos    d(w_geo * pos)/dP          position term, nominal weight 1
  g_cov    d(w_geo * cov)/dP          coverage term, nominal weight 1, over ALL edge points
                                       (no random subsample, so no RNG is consumed)
  g_geo    d(geo loss actually used)/dP   (respects --geo_pos_weight/--geo_cov_weight)
  g_total  gradient of the points before optimizer.step (SDS + geo actually used)
  g_sds    g_total - g_geo
  w_geo, tau

Gradients are of the loss (descent direction = -g). The diagnostic terms are computed on
a detached copy of P, so the optimization graph and the random state are untouched.
Output: $TANGLE_DIAG_OUT (npz), flushed every 100 steps and at the end.

Usage (cwd ControlSketch): python ../tools/tangle_diag_run.py <object_sketching_table_v2.py args>
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

CS = Path(__file__).resolve().parents[1] / "ControlSketch"
ROOT = CS.parent
for p in (str(CS), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import painter_params  # noqa: E402
from losses import geo_loss  # noqa: E402

OUT = os.environ["TANGLE_DIAG_OUT"]
REC = {k: [] for k in ("step", "P", "g_pos", "g_cov", "g_geo", "g_total", "w_geo", "tau")}
STATE = {"step": None, "g_geo": None, "P": None, "g_pos": None, "g_cov": None, "w_geo": None, "tau": None}

_orig_forward = geo_loss.GeoLoss.forward
_orig_step = painter_params.PainterOptimizer.step_


def _diag_terms(self, P, step):
    with torch.enable_grad():
        Q = P.detach().clone().requires_grad_(True)
        V = geo_loss.bezier_polyline(Q, self.M)
        lengths = torch.linalg.vector_norm(V[:, 1:] - V[:, :-1], dim=-1)
        mid = 0.5 * (V[:, 1:] + V[:, :-1])
        tau = self.tau(step)
        progress = min(max(float(step) / self.T, 0.0), 1.0)
        w_geo = float(np.exp(-max(progress - self.geo_hold, 0.0) / self.geo_decay))
        pos = (lengths * geo_loss.pseudo_huber(geo_loss.sample_field(self.D_E, mid, self.size), tau)).sum() \
            / lengths.sum().clamp_min(1e-12)
        g_pos = torch.autograd.grad(w_geo * pos, Q)[0]
        Q2 = P.detach().clone().requires_grad_(True)
        V2 = geo_loss.bezier_polyline(Q2, self.M)
        d = geo_loss.point_to_segments_dist(self.edge_pts, V2, self.chunk)
        cov = (self.edge_w * geo_loss.pseudo_huber(d, tau)).sum() / self.edge_w.sum().clamp_min(1e-12)
        g_cov = torch.autograd.grad(w_geo * cov, Q2)[0]
    return g_pos, g_cov, w_geo, tau


def forward(self, P, step=0, P_init=None, return_terms=False):
    result = _orig_forward(self, P, step=step, P_init=P_init, return_terms=return_terms)
    total = result[0]
    g_geo = (torch.autograd.grad(total, P, retain_graph=True)[0]
             if total.requires_grad else torch.zeros_like(P))
    g_pos, g_cov, w_geo, tau = _diag_terms(self, P, step)
    STATE.update(step=int(step), P=P.detach().cpu().numpy(), g_geo=g_geo.detach().cpu().numpy(),
                 g_pos=g_pos.cpu().numpy(), g_cov=g_cov.cpu().numpy(), w_geo=w_geo, tau=tau)
    return result


def flush():
    if not REC["step"]:
        return
    tmp = OUT + ".tmp.npz"
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in REC.items()})
    os.replace(tmp, OUT)


def step_(self):
    if STATE["step"] is not None:
        pts = self.renderer.get_points_parans()
        g_total = np.stack([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().cpu().numpy()
                            for p in pts])
        for k in ("step", "P", "g_pos", "g_cov", "g_geo", "w_geo", "tau"):
            REC[k].append(STATE[k])
        REC["g_total"].append(g_total)
        if STATE["step"] % 100 == 0:
            flush()
        STATE["step"] = None
    return _orig_step(self)


geo_loss.GeoLoss.forward = forward
painter_params.PainterOptimizer.step_ = step_

if __name__ == "__main__":
    sys.argv = [str(CS / "object_sketching_table_v2.py")] + sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        flush()
