"""SwiftSketch on the real photos (outputs/real_images/plan.md §3, reference): (iii) 500 and F1 of
outputs/auto_improve/final_report.md, the generation of tools/swiftsketch_final_eval.py gen (ncond.generate_n, n 16 /
24 / 32, guidance 2.5 as in its args, batch 24, the line redrawn at 512 / 5.0 -> n<n>_s<seed>_w5.png).
Input: outputs/real_images/data_swift (the npz with CLIPMiddle_layer4_features, tools/swiftsketch_features_add.py).

    python tools/real_images_swift.py SEED     (GPU; CUDA_VISIBLE_DEVICES from the scheduler)
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_final_eval as base  # noqa: E402

OUT = REPO / "outputs/real_images"
MODELS = {
    "iii500": (REPO / "outputs/swiftsketch_runs_3000/cond_iii/milestones/model000010000.pt",
               REPO / "outputs/swiftsketch_runs_3000/cond_iii/refine/model000010000.pt"),
    "F1": (REPO / "outputs/swiftsketch_runs_3000/cond_iii/milestones/model000010000.pt",
           REPO / "outputs/auto_improve/runs/it06_P_E3_10k/model000010000.pt"),
}


def main(seed):
    rows = base.rows_of(OUT / "list_all.txt")
    for name, (diffusion, refine) in MODELS.items():
        out = OUT / "swiftsketch" / name / f"s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run([base.PY, "-m", "ncond.generate_n", "--model", str(diffusion), "--refine", str(refine),
                             "--cut_from", "0", "--list", str(OUT / "list_all.txt"), "--data_root",
                             str(OUT / "data_swift"), "--n", "16", "24", "32", "--seeds", str(seed), "--batch", "24",
                             "--out", str(out)], cwd=base.SS).returncode
        if rc:
            return rc
        for n in (16, 24, 32):
            base.redraw(out, rows, f"n{n}_s{seed}")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
