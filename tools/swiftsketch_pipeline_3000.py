"""tools/swiftsketch_pipeline.py with the teachers of 500 images per class (3,000), into
outputs/swiftsketch_runs_3000/<cond>/; everything else as the runs of (ii) / (iii) with 1,200
images (public weights, diffusion 10,000 steps with the validation of 5K and 10K, the step
fixed at 10K, refinement network 10,000 steps, the same lr, batch, seed and n table).

    cond_ii    ControlSketch teacher, lists/cs_3000_same_as_v2.txt, data root cs_teacher
    cond_iii   V2 teacher, lists/v2_3000_final.txt (written when the remake of 162 images is
               done), data root v2_teacher

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_pipeline_3000.py COND [UNTIL]
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("LAST_STEP", "10000")  # as the runs of 1,200 (read by the module on import)
os.environ.setdefault("FIXED_STEP", "10000")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_pipeline as base  # noqa: E402

base.RUNS = REPO / "outputs/swiftsketch_runs_3000"
base.CONDITIONS = {
    "cond_ii": {"list": base.DATA / "lists/cs_3000_same_as_v2.txt", "root": base.DATA / "cs_teacher",
                "keys": base.KEYS3, "n_values": [16, 24, 32], "cut_from": 0},
    "cond_iii": {"list": base.DATA / "lists/v2_3000_final.txt", "root": base.DATA / "v2_teacher",
                 "keys": base.KEYS3, "n_values": [16, 24, 32], "cut_from": 0},
}

if __name__ == "__main__":
    sys.exit(base.main())
