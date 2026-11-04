"""Shared helpers for the stroke-tangling check (outputs/tangle_check/).

Part instances: each element mask of the SAM 3 cache is split into 8-connected
components; components smaller than MIN_AREA_FRAC of the foreground are dropped.
An element with two or more remaining components is a multi-instance element.

Per stroke (one cubic Bezier, sampled at N_PTS points) and per instance: the
fraction of points within d px of that instance's mask contour.

  (a) straddle: for some multi-instance element, >= FRAC_THR of the points are near
      each of two or more of its instances.
  (b) move: the init instance of a stroke is the instance with the largest fraction of
      init points within d px (none within d -> unassigned). The stroke has moved when,
      in the final shape, < FRAC_THR of its points are near the init instance and
      >= FRAC_THR are near some other instance (shared/coincident contours of
      neighbouring parts therefore do not count as a move).

Revision 1 (after the visual check of the first contact sheets): only elements whose
name is plural (PLURAL_ELEMENTS) are split into instances. A singular element (body,
mane, head, tail, ...) whose SAM 3 mask is cut into pieces by occluders is kept as one
instance (the union of its kept components); otherwise a stroke tracing the body
outline across the cut was counted as a straddle.
"""

from __future__ import annotations

import glob
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs/teacher_v2"
CS_TRAIN = Path("/home/takei/sketch/swiftsketch-controlsketch/controlsketch_var_data/train")
CANVAS = 512
N_PTS = 64
MIN_AREA_FRAC = 0.002
FRAC_THR = 0.2
DS = (4, 6, 8)
EXCLUSIVE = False  # revision 2 candidate (tangle_measure.py --exclusive)
PLURAL_ELEMENTS = {"claws", "ears", "eyes", "feet", "gills", "legs", "paws", "pectoral_fins",
                   "pelvic_fins", "teeth", "toes", "tusks", "wings"}

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_svg(text: str) -> np.ndarray:
    """Return (S, 4, 2) control points of the single-cubic paths in an SVG string."""
    out = []
    for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', text):
        nums = [float(v) for v in re.findall(_NUM, d)]
        if len(nums) != 8 or not d.strip().startswith("M") or "C" not in d:
            raise ValueError(f"unexpected path: {d[:80]}")
        out.append(np.array(nums, dtype=np.float64).reshape(4, 2))
    return np.stack(out) if out else np.zeros((0, 4, 2))


def sample_bezier(cp: np.ndarray, n: int = N_PTS) -> np.ndarray:
    """(S, 4, 2) -> (S, n, 2) points at uniform t."""
    t = np.linspace(0.0, 1.0, n)[None, :, None]
    p0, p1, p2, p3 = (cp[:, i][:, None, :] for i in range(4))
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def cache_dir_for(cls: str, sample: str, n: int = 16) -> Path:
    metas = glob.glob(str(TEACHER / f"runs/T{n}_s0/{cls}/{sample}/*/meta.json"))
    if len(metas) != 1:
        raise FileNotFoundError(f"{cls}/{sample} n={n}: {len(metas)} meta.json")
    h = json.load(open(metas[0]))["cache_hash"]
    return TEACHER / "runs/_semantic_cache" / h


def run_dir(cls: str, sample: str, n: int, root: Path = TEACHER / "runs") -> Path:
    dirs = glob.glob(str(root / f"T{n}_s0/{cls}/{sample}/{sample}_{n}_strokes_T{n}_s0"))
    if len(dirs) != 1:
        raise FileNotFoundError(f"{cls}/{sample} n={n}: {len(dirs)} run dirs")
    return Path(dirs[0])


def load_instances(cache_dir: Path, fg: np.ndarray):
    """Return a list of dicts: element, idx (within element), mask, contour, dist."""
    files = glob.glob(str(cache_dir / "masks_*.npz"))
    if len(files) != 1:
        raise FileNotFoundError(f"{cache_dir}: {len(files)} masks files")
    z = np.load(files[0])
    names = [str(v) for v in z["names"]]
    min_area = MIN_AREA_FRAC * float((fg > 0).sum())
    insts = []
    for i, name in enumerate(names):
        m = z[f"mask_{i:04d}"] > 0
        lab, k = ndimage.label(m, structure=np.ones((3, 3), bool))
        if k == 0:
            continue
        areas = ndimage.sum(m, lab, range(1, k + 1))
        keep = [j + 1 for j in np.argsort(-areas) if areas[j] >= min_area]
        if not keep:
            continue
        comps = ([lab == j for j in keep] if name in PLURAL_ELEMENTS
                 else [np.isin(lab, keep)])
        for idx, comp in enumerate(comps):
            contour = comp & ~ndimage.binary_erosion(comp, structure=np.ones((3, 3), bool))
            dist = ndimage.distance_transform_edt(~contour).astype(np.float32)
            insts.append(dict(element=name, idx=idx, area=int(comp.sum()), mask=comp,
                              contour=contour, dist=dist))
    counts = {}
    for it in insts:
        counts[it["element"]] = counts.get(it["element"], 0) + 1
    for it in insts:
        it["n_in_element"] = counts[it["element"]]
    return insts


def point_dists(insts, pts: np.ndarray) -> np.ndarray:
    """pts (S, P, 2) in canvas px (x, y) -> (I, S, P) distance to each instance contour.
    Points outside the canvas get +inf."""
    S, P, _ = pts.shape
    x = np.rint(pts[..., 0]).astype(int)
    y = np.rint(pts[..., 1]).astype(int)
    inside = (x >= 0) & (x < CANVAS) & (y >= 0) & (y < CANVAS)
    xc, yc = np.clip(x, 0, CANVAS - 1), np.clip(y, 0, CANVAS - 1)
    out = np.empty((len(insts), S, P), np.float32)
    for i, it in enumerate(insts):
        d = it["dist"][yc, xc]
        out[i] = np.where(inside, d, np.inf)
    return out


def straddle(insts, D: np.ndarray, d: float, thr: float = FRAC_THR):
    """D (I, S, P). Returns bool (S,) and, per stroke, the list of (element, [idx...])."""
    S = D.shape[1]
    frac = (D <= d).mean(axis=2)  # (I, S)
    flags = np.zeros(S, bool)
    detail = [[] for _ in range(S)]
    elements = sorted({it["element"] for it in insts if it["n_in_element"] >= 2})
    for el in elements:
        ids = [i for i, it in enumerate(insts) if it["element"] == el]
        near = frac[ids] >= thr  # (k, S)
        hit = near.sum(axis=0) >= 2
        if EXCLUSIVE:
            # a pair (i, j) counts only if >= thr of the points are near i and not j,
            # and >= thr near j and not i (rules out touching instances / narrow gaps)
            close = D[ids] <= d  # (k, S, P)
            hit = np.zeros(S, bool)
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    ea = (close[a] & ~close[b]).mean(axis=1) >= thr
                    eb = (close[b] & ~close[a]).mean(axis=1) >= thr
                    hit |= ea & eb
        for s in np.nonzero(hit)[0]:
            flags[s] = True
            detail[s].append((el, [insts[ids[j]]["idx"] for j in np.nonzero(near[:, s])[0]]))
    return flags, detail


def assign(D: np.ndarray, d: float) -> np.ndarray:
    """(I, S, P) -> (S,) instance index by majority of points' nearest instance
    (points farther than d from every contour do not vote); -1 if no vote."""
    I, S, P = D.shape
    nearest = D.argmin(axis=0)  # (S, P)
    ok = D.min(axis=0) <= d
    out = np.full(S, -1, int)
    for s in range(S):
        v = nearest[s][ok[s]]
        if v.size:
            out[s] = np.bincount(v, minlength=I).argmax()
    return out


def init_assign(D0: np.ndarray, d: float) -> np.ndarray:
    """(I, S, P) -> (S,) instance with the largest near fraction; -1 if none near."""
    frac = (D0 <= d).mean(axis=2)
    out = frac.argmax(axis=0)
    out[frac.max(axis=0) == 0] = -1
    return out


def moves(insts, a0: np.ndarray, D1: np.ndarray, d: float, thr: float = FRAC_THR):
    """Classify per stroke: 'same', 'other_element', 'other_instance', 'unassigned'.
    Returns (labels, final instance or -1)."""
    frac = (D1 <= d).mean(axis=2)  # (I, S)
    res, dest = [], []
    for s, i0 in enumerate(a0):
        if i0 < 0:
            res.append("unassigned"); dest.append(-1)
            continue
        if frac[i0, s] >= thr:
            res.append("same"); dest.append(int(i0))
            continue
        others = [i for i in np.argsort(-frac[:, s]) if i != i0 and frac[i, s] >= thr]
        if not others:
            res.append("same"); dest.append(int(i0))  # left every contour: not a move to another part
            continue
        i1 = int(others[0])
        dest.append(i1)
        res.append("other_element" if insts[i1]["element"] != insts[i0]["element"] else "other_instance")
    return np.array(res), np.array(dest)


def load_image(npz) -> Image.Image:
    return Image.open(io.BytesIO(bytes(npz["image"]))).convert("RGB").resize((CANVAS, CANVAS))


PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207), (174, 199, 232),
           (255, 187, 120), (152, 223, 138), (197, 176, 213), (196, 156, 148)]


def draw_contours(insts, size=CANVAS, only_multi=False) -> Image.Image:
    """White canvas; contour of each instance in its own colour (thickened)."""
    arr = np.full((size, size, 3), 255, np.uint8)
    for k, it in enumerate(insts):
        if only_multi and it["n_in_element"] < 2:
            continue
        c = ndimage.binary_dilation(it["contour"], iterations=1)
        arr[c] = PALETTE[k % len(PALETTE)]
    return Image.fromarray(arr)


def legend_lines(insts):
    return [f"{it['element']}#{it['idx']}" for it in insts]


def draw_strokes(cp: np.ndarray, red=None, base: Image.Image | None = None, width=3) -> Image.Image:
    img = base.copy() if base is not None else Image.new("RGB", (CANVAS, CANVAS), "white")
    dr = ImageDraw.Draw(img)
    pts = sample_bezier(cp, 64)
    red = np.zeros(len(cp), bool) if red is None else red
    for s in sorted(range(len(cp)), key=lambda s: red[s]):
        col = (220, 20, 20) if red[s] else (0, 0, 0)
        dr.line([tuple(p) for p in pts[s]], fill=col, width=width + (1 if red[s] else 0))
    return img
