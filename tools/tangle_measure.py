"""Task 1 of the tangling check: straddle (a) and move (b) on the existing teachers.

V2 teacher: the run's svg_logs/svg_iter0.svg (init) and svg_iter2000.svg (final), both in
the optimization frame, the frame of the SAM 3 masks. final_svg.svg (= the npz key) is
svg_iter2000 with the strokes reordered and a scale + shift into the npz image frame; the
transform is fitted per run and its residual recorded.
ControlSketch teacher: the npz key svg_{n}s of the original train/, mapped into the
optimization frame with the inverse of the n = 16 V2 transform of the same image.

Output (resumable, one JSON line per image): outputs/tangle_check/measure/<method>_n<n>.jsonl

Usage: python tools/tangle_measure.py [--workers 8] [--limit K]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tangle_common import (CS_TRAIN, DS, TEACHER, cache_dir_for, init_assign, load_instances,  # noqa: E402
                           moves, parse_svg, point_dists, run_dir, sample_bezier, straddle)

OUT = TEACHER.parent / "tangle_check/measure_r1"
NS = (16, 24, 32)


def fit_transform(opt_cp: np.ndarray, img_cp: np.ndarray):
    """Fit img = opt * s + t (per axis) with the strokes matched by Hungarian.
    Returns (A (3x2), max residual px, permutation)."""
    def norm(c):
        return (c - c.mean((0, 1))) / c.std()
    C = ((norm(img_cp)[:, None] - norm(opt_cp)[None]) ** 2).sum((2, 3))
    _, perm = linear_sum_assignment(C)
    X = np.c_[opt_cp[perm].reshape(-1, 2), np.ones(opt_cp.size // 2)]
    A = np.linalg.lstsq(X, img_cp.reshape(-1, 2), rcond=None)[0]
    return A, float(np.abs(X @ A - img_cp.reshape(-1, 2)).max()), perm


def apply_inverse(A: np.ndarray, cp: np.ndarray) -> np.ndarray:
    M, t = A[:2], A[2]
    return (cp.reshape(-1, 2) - t) @ np.linalg.inv(M)


def metrics(insts, cp_final, cp_init=None):
    pts_f = sample_bezier(cp_final)
    Df = point_dists(insts, pts_f)
    res = dict(n_strokes=int(len(cp_final)),
               multi_elements=sorted({i["element"] for i in insts if i["n_in_element"] >= 2}),
               instances=[f"{i['element']}#{i['idx']}" for i in insts])
    Di = point_dists(insts, sample_bezier(cp_init)) if cp_init is not None else None
    for d in DS:
        flags, detail = straddle(insts, Df, d)
        r = dict(straddle=int(flags.sum()), straddle_ids=[int(s) for s in np.nonzero(flags)[0]],
                 straddle_detail={int(s): detail[s] for s in np.nonzero(flags)[0]},
                 near_any=float((Df.min(0) <= d).mean()))
        if Di is not None:
            a0 = init_assign(Di, d)
            mv, a1 = moves(insts, a0, Df, d)
            r.update(move_other_element=int((mv == "other_element").sum()),
                     move_other_instance=int((mv == "other_instance").sum()),
                     move_unassigned=int((mv == "unassigned").sum()),
                     move_ids={k: [int(s) for s in np.nonzero(mv == k)[0]]
                               for k in ("other_element", "other_instance")},
                     assign_init=[int(v) for v in a0], assign_final=[int(v) for v in a1])
        res[f"d{d}"] = r
    return res


def one(job):
    cls, sample = job
    out = {}
    try:
        npz = np.load(TEACHER / f"data/{cls}/{sample}.npz")
        insts = load_instances(cache_dir_for(cls, sample), npz["mask"])
        A16 = None
        for n in NS:
            rd = run_dir(cls, sample, n)
            init = parse_svg(open(rd / "svg_logs/svg_iter0.svg").read())
            fin = parse_svg(open(rd / f"svg_logs/svg_iter2000.svg").read())
            key = parse_svg(str(npz[f"svg_{n}s"]))
            A, resid, _ = fit_transform(fin, key)
            if n == 16:
                A16 = A
            r = metrics(insts, fin, init)
            r.update(cls=cls, sample=sample, n=n, method="v2", fit_residual=resid,
                     scale=[float(A[0, 0]), float(A[1, 1])])
            out[("v2", n)] = r
        cs = np.load(CS_TRAIN / f"{cls}/{sample}.npz")
        for n in NS:
            key = parse_svg(str(cs[f"svg_{n}s"]))
            cp = apply_inverse(A16, key).reshape(key.shape)
            r = metrics(insts, cp)
            r.update(cls=cls, sample=sample, n=n, method="cs")
            out[("cs", n)] = r
    except Exception as e:  # noqa: BLE001
        return job, None, repr(e)
    return job, out, None


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exclusive", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    OUT = Path(args.out) if args.out else OUT
    if args.exclusive:
        import tangle_common
        tangle_common.EXCLUSIVE = True
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [tuple(l.split()[:2]) for l in open(TEACHER / "selection_v2.txt") if l.strip()]
    jobs = [(c, s.replace(".npz", "")) for c, s in jobs]
    done = set()
    p = OUT / "cs_n32.jsonl"  # written last for each image
    if p.exists():
        done = {(r["cls"], r["sample"]) for r in map(json.loads, open(p))}
    todo = [j for j in jobs if j not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(jobs)} images, {len(done)} done, {len(todo)} to do", flush=True)
    files = {(m, n): open(OUT / f"{m}_n{n}.jsonl", "a") for m in ("v2", "cs") for n in NS}
    errs = open(OUT / "errors.txt", "a")
    with Pool(args.workers) as pool:
        for k, (job, out, err) in enumerate(pool.imap_unordered(one, todo), 1):
            if err:
                errs.write(f"{job[0]} {job[1]} {err}\n"); errs.flush()
                continue
            for m in ("v2", "cs"):
                for n in NS:
                    files[(m, n)].write(json.dumps(out[(m, n)]) + "\n")
                    files[(m, n)].flush()
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
