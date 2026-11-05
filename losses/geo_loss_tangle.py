"""Coverage-term variants against stroke tangling (outputs/tangle_fix/, task 6).

A copy-and-extend of ``losses.geo_loss.GeoLoss``; the original file is not changed.
Only the coverage term differs; the position term, tangent term, anchor and the
weight schedule are the parent's.

cov_mode
  "v2"      the parent's coverage term, unchanged (default; bit-identical to V2).
  "inst"    each reference edge pixel pulls only the strokes allowed for it:
              - a pixel on the outline (foreground) contour: every stroke;
              - a pixel on the contour of an element instance (8-connected component
                of the element mask): the strokes whose initial P0 was placed on that
                instance;
              - a pixel of an element that received no stroke: every stroke (as V2);
              - a pixel only on instances without strokes, of an element that has
                strokes elsewhere: no stroke (left out of the term);
            a pixel on several contours takes the union.
  "orient"  every (edge pixel, layer instance) pair carries the tangent of that
            instance's contour, oriented with the part on the LEFT of the direction of
            travel (outward normal n from the gradient of the signed distance, positive
            outside; image y points down, so t = (n_y, -n_x)). Pairs of one pixel with
            the same 8-bin direction are merged. A pair pulls only the segments whose
            direction (P0 -> P3 parameter order) is in the same or an adjacent bin of
            8 (over 360 degrees). A pair with no such segment gets the distance
            ORIENT_CAP (64 px) with zero gradient.

Edge pixels are those of the reference (``ref["edge_mask"]``, after the short-component
filter), with the reference weights ``edge_w``. The random subsample of
``cov_subsample`` points per step is kept.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, label

from losses.geo_loss import GeoLoss, bezier_polyline, pseudo_huber

N_BINS = 8
ORIENT_CAP = 64.0
EIGHT = np.ones((3, 3), dtype=bool)


def inner_contour(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask, structure=EIGHT)


def outward_normal(mask: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """[H,W,2] unit outward normal (x, y) from the signed distance (positive outside)."""
    mask = np.asarray(mask, dtype=bool)
    sdf = distance_transform_edt(~mask) - distance_transform_edt(mask)
    sdf = gaussian_filter(sdf.astype(np.float64), sigma)
    gy, gx = np.gradient(sdf)
    norm = np.maximum(np.hypot(gx, gy), 1e-9)
    return np.stack([gx / norm, gy / norm], axis=-1)


def left_tangent(normal: np.ndarray) -> np.ndarray:
    """Tangent with the region on the left of travel, in image coordinates (y down)."""
    return np.stack([normal[..., 1], -normal[..., 0]], axis=-1)


def angle_bin(dx, dy, n_bins: int = N_BINS):
    """Direction bin of 360 degrees; works on numpy arrays and torch tensors."""
    if isinstance(dx, torch.Tensor):
        ang = torch.atan2(dy, dx)
        return torch.floor((ang + math.pi) / (2 * math.pi) * n_bins).long().remainder(n_bins)
    ang = np.arctan2(dy, dx)
    return np.mod(np.floor((ang + np.pi) / (2 * np.pi) * n_bins).astype(np.int64), n_bins)


def element_instances(part_masks: Dict[str, np.ndarray]) -> List[dict]:
    """Instances (8-connected components) of every element layer (not 'outline')."""
    out = []
    for part, mask in part_masks.items():
        if part == "outline":
            continue
        lab, k = label(np.asarray(mask) > 0, structure=EIGHT)
        for j in range(1, k + 1):
            comp = lab == j
            out.append(dict(part=part, comp=comp, contour=inner_contour(comp)))
    return out


def assign_strokes(instances: List[dict], stroke_parts: Sequence[str], p0: np.ndarray) -> np.ndarray:
    """Instance index per stroke (-1 for outline strokes): among the instances of the
    stroke's element, the one whose contour is nearest to P0."""
    out = np.full(len(stroke_parts), -1, dtype=np.int64)
    dist_cache = {}
    for k, part in enumerate(stroke_parts):
        cand = [i for i, it in enumerate(instances) if it["part"] == part]
        if not cand:
            continue
        x = int(np.clip(round(float(p0[k, 0])), 0, instances[cand[0]]["comp"].shape[1] - 1))
        y = int(np.clip(round(float(p0[k, 1])), 0, instances[cand[0]]["comp"].shape[0] - 1))
        best, best_d = cand[0], np.inf
        for i in cand:
            if i not in dist_cache:
                dist_cache[i] = distance_transform_edt(~instances[i]["contour"])
            d = dist_cache[i][y, x]
            if d < best_d:
                best, best_d = i, d
        out[k] = best
    return out


class GeoLossTangle(GeoLoss):
    """GeoLoss with the coverage variants above. ``context`` (set before the first
    forward for "inst"/"orient") holds: part_masks (dict part -> HxW array, 'outline'
    = foreground), stroke_parts (list per stroke), p0 (S,2 initial P0 in pixels)."""

    def __init__(self, ref, *args, cov_mode: str = "v2", context: Optional[dict] = None, **kwargs):
        super().__init__(ref, *args, **kwargs)
        if cov_mode not in ("v2", "inst", "orient"):
            raise ValueError(f"unknown cov_mode {cov_mode}")
        self.cov_mode = cov_mode
        self.info: Dict[str, object] = {"cov_mode": cov_mode}
        if cov_mode != "v2":
            if context is None:
                raise ValueError(f"cov_mode {cov_mode} needs the stroke/mask context")
            self._build(ref, context)

    # ------------------------------------------------------------------ build
    def _build(self, ref, ctx):
        edge_mask = np.asarray(ref["edge_mask"], dtype=bool)
        wmap = np.zeros(edge_mask.shape, np.float32)
        ep = ref["edge_pts"].detach().cpu().numpy().astype(np.int64)
        wmap[ep[:, 1], ep[:, 0]] = ref["edge_w"].detach().cpu().numpy()
        part_masks = {k: np.asarray(v) > 0 for k, v in ctx["part_masks"].items()}
        stroke_parts = list(ctx["stroke_parts"])
        S = len(stroke_parts)
        instances = element_instances(part_masks)
        stroke_inst = assign_strokes(instances, stroke_parts, np.asarray(ctx["p0"], dtype=np.float64))
        self.info.update(n_instances=len(instances),
                         stroke_instance=[int(v) for v in stroke_inst],
                         instances=[f"{it['part']}#{j}" for j, it in enumerate(instances)])
        if self.cov_mode == "inst":
            self._build_inst(edge_mask, wmap, part_masks, stroke_parts, instances, stroke_inst, S)
        else:
            self._build_orient(edge_mask, wmap, part_masks, instances)

    def _build_inst(self, edge_mask, wmap, part_masks, stroke_parts, instances, stroke_inst, S):
        H, W = edge_mask.shape
        everyone = np.zeros(edge_mask.shape, bool)
        if "outline" in part_masks:
            everyone |= inner_contour(part_masks["outline"])
        allowed = {}  # pixel index -> set of strokes
        covered = np.zeros(edge_mask.shape, bool)
        parts_with_strokes = {p for p in stroke_parts if p != "outline"}
        for i, it in enumerate(instances):
            c = it["contour"] & edge_mask
            covered |= c
            if it["part"] not in parts_with_strokes:
                everyone |= c
                continue
            strokes = set(np.nonzero(stroke_inst == i)[0].tolist())
            for idx in np.flatnonzero(c):
                allowed.setdefault(int(idx), set()).update(strokes)
        everyone |= edge_mask & ~covered  # edge pixels on no element contour: as V2
        ys, xs = np.nonzero(edge_mask)
        flat = ys * W + xs
        keep, rows = [], []
        for q, idx in enumerate(flat):
            row = np.zeros(S, bool)
            if everyone.flat[idx]:
                row[:] = True
            else:
                for s in allowed.get(int(idx), ()):
                    row[s] = True
            if row.any():
                keep.append(q)
                rows.append(row)
        keep = np.asarray(keep, dtype=np.int64)
        dev = self.edge_pts.device
        self.register_buffer("cov_pts", torch.from_numpy(np.stack([xs[keep], ys[keep]], 1).astype(np.float32)).to(dev))
        self.register_buffer("cov_w", torch.from_numpy(wmap[ys[keep], xs[keep]]).to(dev))
        self.register_buffer("cov_allow", torch.from_numpy(np.stack(rows)).to(dev))  # (Q', S)
        self.info.update(q_total=int(len(flat)), q_kept=int(len(keep)),
                         q_everyone=int(everyone[edge_mask].sum()),
                         q_dropped=int(len(flat) - len(keep)))

    def _build_orient(self, edge_mask, wmap, part_masks, instances):
        layers = []
        if "outline" in part_masks:
            layers.append(part_masks["outline"])
        layers += [it["comp"] for it in instances]
        best = {}  # (pixel index, bin) -> weight
        H, W = edge_mask.shape
        for mask in layers:
            c = inner_contour(mask) & edge_mask
            if not c.any():
                continue
            t = left_tangent(outward_normal(mask))
            ys, xs = np.nonzero(c)
            bins = angle_bin(t[ys, xs, 0], t[ys, xs, 1])
            for y, x, b in zip(ys, xs, bins):
                key = (int(y * W + x), int(b))
                best[key] = max(best.get(key, 0.0), float(wmap[y, x]))
        # edge pixels on no layer contour (thin layers): keep them with all directions
        on_layer = np.zeros(edge_mask.size, bool)
        for idx, _ in best:
            on_layer[idx] = True
        self.info["q_any_direction"] = int((edge_mask.ravel() & ~on_layer).sum())
        for idx in np.flatnonzero(edge_mask.ravel() & ~on_layer):
            best[(int(idx), -1)] = float(wmap.flat[idx])
        keys = list(best)
        idx = np.array([k[0] for k in keys], dtype=np.int64)
        dev = self.edge_pts.device
        self.register_buffer("cov_pts", torch.from_numpy(
            np.stack([idx % W, idx // W], 1).astype(np.float32)).to(dev))
        self.register_buffer("cov_w", torch.tensor([best[k] for k in keys], dtype=torch.float32, device=dev))
        self.register_buffer("cov_bin", torch.tensor([k[1] for k in keys], dtype=torch.long, device=dev))
        self.info.update(q_total=int(edge_mask.sum()), q_pairs=len(keys))

    # ---------------------------------------------------------------- forward
    def _masked_cov(self, V, tau):
        points, weights = self.cov_pts, self.cov_w
        extra = self.cov_allow if self.cov_mode == "inst" else self.cov_bin
        if self.cov_subsample > 0 and points.shape[0] > self.cov_subsample:
            sel = torch.randperm(points.shape[0], device=points.device)[: self.cov_subsample]
            points, weights, extra = points[sel], weights[sel], extra[sel]
        n, m1, _ = V.shape
        A = V[:, :-1].reshape(-1, 2)
        B = V[:, 1:].reshape(-1, 2)
        seg = B - A
        len_sq = seg.square().sum(-1).clamp_min(1e-12)
        if self.cov_mode == "inst":
            seg_stroke = torch.arange(n, device=V.device).repeat_interleave(m1 - 1)
        else:
            seg_bin = angle_bin(seg[:, 0], seg[:, 1])
        dists = []
        for start in range(0, points.shape[0], self.chunk):
            p = points[start:start + self.chunk].to(V.dtype)
            off = p[:, None, :] - A[None]
            proj = ((off * seg[None]).sum(-1) / len_sq[None]).clamp(0.0, 1.0)
            closest = A[None] + proj[..., None] * seg[None]
            d2 = (p[:, None, :] - closest).square().sum(-1)
            e = extra[start:start + self.chunk]
            if self.cov_mode == "inst":
                ok = e[:, seg_stroke]
            else:
                diff = (e[:, None] - seg_bin[None, :]).remainder(N_BINS)
                ok = (diff <= 1) | (diff >= N_BINS - 1) | (e[:, None] < 0)
            big = torch.full_like(d2, 1e12)
            dmin = torch.where(ok, d2, big).min(dim=1).values
            any_ok = ok.any(dim=1)
            d = torch.sqrt(dmin.clamp_min(1e-12))
            d = torch.where(any_ok, d, torch.full_like(d, ORIENT_CAP))
            dists.append(d)
        d = torch.cat(dists)
        return (weights * pseudo_huber(d, tau)).sum() / weights.sum().clamp_min(1e-12)

    def forward(self, P, step=0, P_init=None, return_terms=False):
        if self.cov_mode == "v2" or self.w_cov == 0.0:
            return super().forward(P, step=step, P_init=P_init, return_terms=return_terms)
        # Run the parent without its coverage term, then add ours with the same weight
        # schedule; the logs are rebuilt so that "cov" and "total" are ours.
        w_cov = self.w_cov
        self.w_cov = 0.0
        try:
            result = super().forward(P, step=step, P_init=P_init, return_terms=True)
        finally:
            self.w_cov = w_cov
        total, logs, terms = result
        V = bezier_polyline(P, self.M)
        cov = self._masked_cov(V, self.tau(step))
        total = total + logs["w_geo"] * self.w_cov * cov
        logs = dict(logs)
        logs["cov"] = float(cov.detach().cpu())
        logs["total"] = float(total.detach().cpu())
        if return_terms:
            terms = dict(terms)
            terms["cov"] = cov
            return total, logs, terms
        return total, logs
