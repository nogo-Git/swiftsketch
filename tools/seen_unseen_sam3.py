"""SAM 3 of the Unseen images of the Seen / Unseen large evaluation, with the code of the Seen runs.

The SAM 3 of the 600 Seen images (outputs/opt_compare/sam3, runs/_semantic_cache, 11/4) was made by
tools/teacher_v2.py sam3 (through tools/opt_compare.py sam3) at commit 67e8d749267. This runs the same
function, teacher_v2.sam3_list, imported from the git worktree of that commit
(~/sketch/swiftsketch_wt_67e8, so its ControlSketch/ and configs/element_weights_v2 are used), with
its output directory set to outputs/seen_unseen_large/v2_unseen:
    v2_unseen/sam3/<class>/<sample>.json            the elements (as opt_compare/sam3)
    v2_unseen/runs/_semantic_cache/<hash>/...       the cache that the V2 runs of the Unseen images
                                                    then read (tools/seen_unseen_v2_dist.sh, SUL_BASE =
                                                    v2_unseen)
Before every image: another user on the GPU -> exit 3 (sam3_list's YIELD). Done images are skipped.

Usage: CUDA_VISIBLE_DEVICES=UUID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
           python tools/seen_unseen_sam3.py LIST          (LIST: "class /path/<sample>.npz" per line)
"""

import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
WORKTREE = Path.home() / "sketch/swiftsketch_wt_67e8"
OUT = MAIN / "outputs/seen_unseen_large/v2_unseen"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.path.insert(0, str(WORKTREE / "tools"))
    import teacher_v2

    if Path(teacher_v2.__file__).resolve().parent != WORKTREE / "tools":
        raise SystemExit(f"teacher_v2 imported from {teacher_v2.__file__}, not the worktree")
    teacher_v2.OUT = OUT
    return teacher_v2.sam3_list(Path(sys.argv[1]).resolve())


if __name__ == "__main__":
    sys.exit(main())
