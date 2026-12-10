#!/usr/bin/env python3
"""ncond.generate_n on the CPU (the user's request of 12/10 evening: if the Unseen n = 16, seed 0 generation of F1cs
has not started on a GPU by 21:00, generate it on the CPU of npalgpu01, nice 10, 4 threads, batch 24).

generate_n (unchanged, imported) calls torch.cuda.synchronize() around each batch for its timing; without a GPU that
call fails, so it is replaced by a no-op here; the diffusion object builds its training losses (LPIPS, not used
in sampling) on args.device = 0, so that is "cpu" here. Nothing else is changed: the same models, guidance, seeding
(seed * 1000 + n per (seed, n)) and batch. The CPU draws other noise than a GPU for the same seed, so the output goes
to its own directory (outputs/cs_f1/gen_cpu/...), never mixed with the GPU one.

    CUDA_VISIBLE_DEVICES= python tools/cs_f1_cpu_gen.py --threads 4 <the arguments of ncond.generate_n>
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    argv = sys.argv[1:]
    threads = 4
    if argv[:1] == ["--threads"]:
        threads, argv = int(argv[1]), argv[2:]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(threads)
    torch.cuda.synchronize = lambda *a, **k: None
    assert not torch.cuda.is_available()
    os.chdir(REPO / "SwiftSketch")
    sys.path.insert(0, str(REPO / "SwiftSketch"))
    from ncond import generate_n

    orig = generate_n.create_gaussian_diffusion

    def create_gaussian_diffusion(args):   # the training losses (LPIPS) are built on args.device; unused in sampling
        args.device = "cpu"
        return orig(args)

    generate_n.create_gaussian_diffusion = create_gaussian_diffusion
    sys.argv = ["ncond.generate_n", *argv]
    return generate_n.main()


if __name__ == "__main__":
    sys.exit(main())
