"""object_sketching.py that also saves the strokes at chosen iterations.

The optimisation is unchanged. PainterOptimizer.step_ is wrapped so that

  snapshots/svg_init.svg       the initial placement, before the first update
  snapshots/svg_iter<e>.svg    after the update of loop index e, for every e in
                               --snapshot_iters (the naming of svg_logs/, so
                               snapshots/svg_iter2000.svg is the state that
                               svg_logs/svg_iter2000.svg and final_svg.svg hold)
  snapshots/parts.json         the part assigned to every stroke and the part
                               contours of the semantic initialization (the
                               contours semantic_stroke_analysis.csv measures
                               against), written before the first update

are written into the run directory. Every save keeps the CPU, CUDA, NumPy and
Python random states as they were (saved and restored, as --grad_log does),
so the run draws the same random numbers as without the snapshots.

Usage: python object_sketching_snapshots.py [--snapshot_iters 0,100,250,500,1000,2000]
           <object_sketching.py arguments>
"""

import json
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import painter_params  # noqa: E402

DEFAULT_ITERS = "0,100,250,500,1000,2000"


def _pop_snapshot_iters(argv):
    """Remove --snapshot_iters VALUE from argv and return the iterations."""
    value = DEFAULT_ITERS
    if "--snapshot_iters" in argv:
        i = argv.index("--snapshot_iters")
        value = argv[i + 1]
        del argv[i:i + 2]
    return {int(v) for v in value.split(",") if v.strip()}


SNAPSHOT_ITERS = _pop_snapshot_iters(sys.argv)


class _KeepRandomState:
    def __enter__(self):
        self.cpu = torch.random.get_rng_state()
        self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.numpy = np.random.get_state()
        self.python = random.getstate()

    def __exit__(self, *exc):
        torch.random.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)
        np.random.set_state(self.numpy)
        random.setstate(self.python)
        return False


def _write_parts(renderer, path):
    contours = renderer.semantic_part_contours or {}
    data = {
        "stroke_parts": list(renderer.semantic_stroke_parts or []),
        "part_contours": {
            part: [{"points": np.asarray(c["points"], dtype=float).tolist(),
                    "closed": bool(c.get("closed", True))} for c in items]
            for part, items in contours.items()
        },
        "canvas": [int(renderer.canvas_width), int(renderer.canvas_height)],
    }
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


_original_step = painter_params.PainterOptimizer.step_


def _step_with_snapshots(self):
    epoch = getattr(self, "_snapshot_epoch", 0)
    folder = Path(self.args.output_dir) / "snapshots"
    if epoch == 0:
        with _KeepRandomState():
            os.makedirs(folder, exist_ok=True)
            self.renderer.save_svg(str(folder), "svg_init")
            _write_parts(self.renderer, folder / "parts.json")
    _original_step(self)
    if epoch in SNAPSHOT_ITERS:
        with _KeepRandomState():
            self.renderer.save_svg(str(folder), f"svg_iter{epoch}")
    self._snapshot_epoch = epoch + 1


painter_params.PainterOptimizer.step_ = _step_with_snapshots

if __name__ == "__main__":
    sys.argv[0] = str(HERE / "object_sketching.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
