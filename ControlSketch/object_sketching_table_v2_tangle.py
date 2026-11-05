"""object_sketching_table_v2.py with the tangling countermeasures of outputs/tangle_fix/.

The existing files are not changed: this wrapper replaces, at run time,
  * losses.geo_loss.GeoLoss by losses.geo_loss_tangle.GeoLossTangle (--cov_mode), and
  * painter_params.Painter.get_path (--init_orient 1),
then runs object_sketching_table_v2.py unchanged.

  --cov_mode v2|inst|orient   coverage term (see losses/geo_loss_tangle.py); default v2
  --init_orient 0|1           1: P1..P3 = P0 + (1/3, 2/3, 1) * L * t, with t the unit
                              tangent of the contour at P0 with the part on the left
                              (outline strokes: the foreground mask; element strokes:
                              the instance of their element whose contour is nearest
                              to P0), L = ORIENT_LEN px. The six random.random() draws
                              of the original are still made, so the random stream
                              after the initialization is the same. Default 0.

With the defaults the run is the V2 run (checked on the initial points and the
iteration-0 losses). <run dir>/tangle_info.json records the mode, the stroke -> instance
assignment and the initial tangents.

Usage: python object_sketching_table_v2_tangle.py [--cov_mode M] [--init_orient 0|1]
       <object_sketching_table_v2.py arguments>
"""

import json
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import painter_params  # noqa: E402
from losses import geo_loss, geo_loss_tangle  # noqa: E402

ORIENT_LEN = 12.8  # px; the original random walk spreads +-0.025 * 512 per step
REG = {"renderer": None, "cov_mode": "v2", "init_orient": False, "tangents": {}}


def _pop(argv, name, default):
    if name in argv:
        i = argv.index(name)
        value = argv[i + 1]
        del argv[i:i + 2]
        return value
    return default


def _info_path(renderer):
    out = getattr(renderer.args, "output_dir", None) if renderer is not None else None
    return Path(out) / "tangle_info.json" if out else None


def _write_info(update):
    path = _info_path(REG["renderer"])
    if path is None:
        return
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(update)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


# ---------------------------------------------------------------- init orientation
_orig_init_image = painter_params.Painter.init_image
_orig_get_path = painter_params.Painter.get_path
_normal_cache = {}


def _tangent_at(renderer, part, x, y):
    masks = renderer.semantic_part_masks or {}
    if part in masks and part != "outline":
        key_masks = masks[part]
        insts = _normal_cache.setdefault(("inst", part), geo_loss_tangle.element_instances({part: key_masks}))
        k = geo_loss_tangle.assign_strokes(insts, [part], np.array([[x, y]]))[0]
        key, mask = (part, int(k)), insts[int(k)]["comp"]
    else:
        mask = np.asarray(masks["outline"] if "outline" in masks else renderer.mask.detach().cpu().numpy()) > 0
        key = ("outline", 0)
    if key not in _normal_cache:
        _normal_cache[key] = geo_loss_tangle.left_tangent(geo_loss_tangle.outward_normal(mask))
    t = _normal_cache[key]
    yi = int(np.clip(round(y), 0, t.shape[0] - 1))
    xi = int(np.clip(round(x), 0, t.shape[1] - 1))
    v = t[yi, xi]
    return v / max(float(np.hypot(v[0], v[1])), 1e-9), key


def init_image(self):
    REG["renderer"] = self
    return _orig_init_image(self)


def get_path(self):
    if not REG["init_orient"] or not self.use_init_method:
        return _orig_get_path(self)
    import pydiffvg
    import torch
    k = self.strokes_counter
    p0 = self.inds_normalised[k]
    parts = self.semantic_stroke_parts or []
    part = parts[k] if k < len(parts) else "outline"
    t, key = _tangent_at(self, part, p0[0] * self.canvas_width, p0[1] * self.canvas_height)
    REG["tangents"][k] = dict(part=part, layer=f"{key[0]}#{key[1]}", p0_px=[p0[0] * self.canvas_width,
                              p0[1] * self.canvas_height], tangent=[float(t[0]), float(t[1])])
    self.num_control_points = torch.zeros(self.num_segments, dtype=torch.int32) + (self.control_points_per_seg - 2)
    self.initial_points.append(p0)
    points = [(float(p0[0]), float(p0[1]))]
    for _ in range(self.num_segments * (self.control_points_per_seg - 1) * 2):
        random.random()  # the original draws two per control point; keep the stream
    for j in range(1, self.control_points_per_seg):
        f = ORIENT_LEN * j / (self.control_points_per_seg - 1)
        p = (float(p0[0] + f * t[0] / self.canvas_width), float(p0[1] + f * t[1] / self.canvas_height))
        points.append(p)
        self.initial_points.append(p)
    points = torch.tensor(points, dtype=torch.float32).to(self.device)  # as the original (float32 for diffvg)
    points[:, 0] *= self.canvas_width
    points[:, 1] *= self.canvas_height
    path = pydiffvg.Path(num_control_points=self.num_control_points, points=points,
                         stroke_width=torch.tensor(self.width), is_closed=False)
    self.strokes_counter += 1
    return path


# ---------------------------------------------------------------- coverage variants
class GeoLossSwitch(geo_loss_tangle.GeoLossTangle):
    def __init__(self, ref, *args, **kwargs):
        mode = REG["cov_mode"]
        ctx = None
        r = REG["renderer"]
        if mode != "v2":
            ctx = dict(part_masks=r.semantic_part_masks, stroke_parts=r.semantic_stroke_parts,
                       p0=np.stack([s.points[0].detach().cpu().numpy() for s in r.shapes]))
        super().__init__(ref, *args, cov_mode=mode, context=ctx, **kwargs)
        info = dict(self.info)
        if r is not None:
            info["initial_control_points"] = [s.points.detach().cpu().numpy().tolist() for s in r.shapes]
        info.update(init_orient=REG["init_orient"], orient_len_px=ORIENT_LEN,
                    stroke_parts=list(r.semantic_stroke_parts or []) if r is not None else None,
                    tangents=REG["tangents"])
        _write_info(info)


if __name__ == "__main__":
    argv = sys.argv[1:]
    REG["cov_mode"] = _pop(argv, "--cov_mode", "v2")
    REG["init_orient"] = _pop(argv, "--init_orient", "0") == "1"
    if REG["cov_mode"] not in ("v2", "inst", "orient"):
        raise SystemExit(f"unknown --cov_mode {REG['cov_mode']}")
    painter_params.Painter.init_image = init_image
    painter_params.Painter.get_path = get_path
    geo_loss.GeoLoss = GeoLossSwitch
    print(f"[tangle] cov_mode={REG['cov_mode']} init_orient={int(REG['init_orient'])}", flush=True)
    sys.argv = [str(HERE / "object_sketching_table_v2.py")] + argv
    runpy.run_path(sys.argv[0], run_name="__main__")
