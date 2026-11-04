"""Task 4 of the tangling check: which term makes strokes straddle (diagnostic).

Inputs: outputs/tangle_check/diag/runs/<cond>/lion/<s>/<s>_16_strokes_<cond>_s0/
  svg_logs/svg_iter<k>.svg (every 20) and diag_grads.npz (tools/tangle_diag_run.py).
Metric: (a) revision 2 (plural elements, exclusive straddle), d = 6 px.

1. (a) per condition at the saved iterations 0..400 by 20 and 500..2000 by 100 (SVG,
   after the update of that iteration) -> curve_a.png, metrics_a.csv. Supplementary:
   (a) from the recorded pre-update control points every 5 steps -> curve_a_fine.png.
2. Attribution. For every stroke that starts to straddle at step t* (first step with
   the flag on for >= 10 of the 20 steps from t*), home = the straddled instance with
   the larger near fraction at max(0, t* - 20), target = the other one of the pair. Over the 20
   steps before t* (fewer when t* < 20): let S be the curve points (of 64) within d of the
   target contour at t*, and f(P) the mean distance of S to the target contour. For each
   term X, approach_X = mean_t grad_P f . g_X (= -grad f . F_X; > 0: X pulls S toward the
   target). X = pos, cov, sds = g_total - g_geo; the actual approach is -(f(P[t+1]) - f(P[t])).
   Gradients are raw (before Adam's per-parameter scaling), so they say which term
   pulls, not the step size.
   -> attribution.csv, attribution.md
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tangle_common  # noqa: E402
from tangle_common import TEACHER, cache_dir_for, load_instances, parse_svg, point_dists, sample_bezier, straddle  # noqa: E402

tangle_common.EXCLUSIVE = True
ROOT = TEACHER.parent.parent
D = ROOT / "outputs/tangle_check/diag"
OUT = D / "analysis"
CONDS = ["v2", "posonly", "covonly"]
SAVED = list(range(0, 401, 20)) + list(range(500, 2001, 100))
FINE = 5
DPX = 6
WIN = 20
ACTIVE = {"v2": ("pos", "cov"), "posonly": ("pos",), "covonly": ("cov",)}
COLORS = {"v2": "#2a78d6", "posonly": "#eb6834", "covonly": "#1baf7a"}


def samples():
    return [l.split()[0] for l in open(D / "selection.txt") if l.strip() and not l.startswith("#")]


def run_dir(c, s):
    return D / f"runs/{c}/lion/{s}/{s}_16_strokes_{c}_s0"


def flags_at(insts, cp):
    f, det = straddle(insts, point_dists(insts, sample_bezier(cp)), DPX)
    return f, det


def attribution(c, s, insts, z):
    P, steps = z["P"], z["step"]
    T = len(steps)
    flags = np.zeros((T, P.shape[1]), bool)
    dets = [None] * T
    for t in range(T):
        flags[t], dets[t] = flags_at(insts, P[t])
    edt = {}

    def dist_and_grad(i, q):
        """distance of points q (m, 2) to instance i's contour and its gradient wrt q."""
        if i not in edt:
            _, ind = ndimage.distance_transform_edt(~insts[i]["contour"], return_indices=True)
            edt[i] = ind
        x = np.clip(np.rint(q[:, 0]).astype(int), 0, 511)
        y = np.clip(np.rint(q[:, 1]).astype(int), 0, 511)
        nearest = np.stack([edt[i][1][y, x], edt[i][0][y, x]], 1).astype(float)
        v = q - nearest
        dist = np.linalg.norm(v, axis=1)
        return dist, v / np.maximum(dist[:, None], 1e-6)

    tt = np.linspace(0, 1, 64)
    B = np.stack([(1 - tt) ** 3, 3 * (1 - tt) ** 2 * tt, 3 * (1 - tt) * tt ** 2, tt ** 3], 1)  # (64, 4)
    g_sds = z["g_total"] - z["g_geo"]
    out = []
    for k in range(P.shape[1]):
        ts = None
        for t in range(1, T - WIN):
            if flags[t, k] and not flags[t - 1, k] and flags[t:t + WIN, k].sum() >= WIN // 2:
                ts = t
                break
        if ts is None:
            continue
        el, ixs = dets[ts][k][0]
        ids = [i for i, it in enumerate(insts) if it["element"] == el and it["idx"] in ixs]
        t0 = max(0, ts - WIN)
        D0 = point_dists(insts, sample_bezier(P[t0][k:k + 1]))
        near = (D0[ids, 0] <= DPX).mean(axis=1)
        home = ids[int(np.argmax(near))]
        target = next(i for i in ids if i != home)
        # the curve points that are near the target at t* (they make the straddle)
        q_ts = B @ P[ts, k]
        sel = dist_and_grad(target, q_ts)[0] <= DPX
        Bs = B[sel]
        # f(P) = mean distance of those curve points to the target contour;
        # approach_X = -grad f . F_X = grad f . g_X  (> 0: the term pulls toward the target)
        acc = {x: [] for x in ("pos", "cov", "sds", "disp")}
        f_hist = []
        for t in range(t0, ts + 1):
            q = Bs @ P[t, k]
            dist, gq = dist_and_grad(target, q)
            f_hist.append(dist.mean())
            if t == ts:
                break
            gradf = Bs.T @ gq / len(q)  # (4, 2)
            for x, g in (("pos", z["g_pos"]), ("cov", z["g_cov"]), ("sds", g_sds)):
                acc[x].append(float((gradf * g[t, k]).sum()))
        acc["disp"] = list(-np.diff(f_hist))
        row = dict(cond=c, sample=s, stroke=k, t_start=int(steps[ts]), element=el,
                   home=f"{el}#{insts[home]['idx']}", target=f"{el}#{insts[target]['idx']}",
                   w_geo=float(z["w_geo"][ts]), n_pts=int(sel.sum()),
                   f_before=float(f_hist[0]), f_at=float(f_hist[-1]))
        for x in ("pos", "cov", "sds", "disp"):
            row[f"approach_{x}"] = float(np.mean(acc[x])) if acc[x] else 0.0
        out.append(row)
    fine = [(int(steps[t]), int(flags[t].sum())) for t in range(0, T, FINE)]
    return out, fine, int(flags[0].sum())


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def plot(curves, xs, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.9))
    for c in CONDS:
        if c not in curves:
            continue
        M = np.array(curves[c], float)
        for line in M:
            ax.plot(xs[:len(line)], line, color=COLORS[c], alpha=0.18, lw=0.8)
        ax.plot(xs[:M.shape[1]], M.mean(0), color=COLORS[c], lw=2.5,
                label={"v2": "V2 (pos + cov)", "posonly": "position only", "covonly": "coverage only"}[c]
                + f"  ({len(M)} images)")
    ax.axvline(400, color="#888", lw=1, ls="--")
    ax.text(410, ax.get_ylim()[1] * 0.97, "geo weight starts decaying", fontsize=8, color="#555", va="top")
    ax.set_xlabel("iteration")
    ax.set_ylabel("straddling strokes per image (n = 16)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_a, attr, curves, fines, init_straddle = [], [], {}, {}, {}
    for s in samples():
        npz = np.load(TEACHER / f"data/lion/{s}.npz")
        insts = load_instances(cache_dir_for("lion", s), npz["mask"])
        for c in CONDS:
            rd = run_dir(c, s)
            if not ((rd / "final_svg.svg").exists() and (rd / "diag_grads.npz").exists()):
                continue
            line = []
            for it in SAVED:
                f, _ = flags_at(insts, parse_svg(open(rd / f"svg_logs/svg_iter{it}.svg").read()))
                rows_a.append(dict(cond=c, sample=s, iter=it, a_d6=int(f.sum())))
                line.append(int(f.sum()))
            curves.setdefault(c, []).append(line)
            z = np.load(rd / "diag_grads.npz")
            assert z["P"].shape[1] == len(parse_svg(open(rd / "final_svg.svg").read())), "stroke count"
            a, fine, n0 = attribution(c, s, insts, z)
            init_straddle[c] = init_straddle.get(c, 0) + n0
            attr += a
            fines.setdefault(c, []).append([v for _, v in fine])
            fine_x = [t for t, _ in fine]
    write_csv(OUT / "metrics_a.csv", rows_a)
    write_csv(OUT / "attribution.csv", attr)
    plot(curves, SAVED, OUT / "curve_a.png", "(a) by condition, lion 10 images, n=16 seed 0 (thin: image, thick: mean)")
    if fines:
        plot(fines, fine_x, OUT / "curve_a_fine.png",
             "(a) from pre-update control points every 5 steps (supplementary)")
    md = ["| 条件 | 画像数 | 跨り始めたストローク | 開始の反復 中央値 | pos 方向成分 | cov 方向成分 | SDS 方向成分 | 実際の移動 | "
          "pos が最大 | cov が最大 | SDS が最大 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        aa = [r for r in attr if r["cond"] == c]
        if not aa:
            continue
        terms = list(ACTIVE[c]) + ["sds"]
        best = [max(terms, key=lambda x: r[f"approach_{x}"]) for r in aa]
        med = lambda x: float(np.median([r[f"approach_{x}"] for r in aa]))  # noqa: E731
        md.append(f"| {c} | {len(curves.get(c, []))} | {len(aa)} | {np.median([r['t_start'] for r in aa]):.0f} | "
                  + " | ".join(f"{med(x):.3g}" if x in terms else "—" for x in ("pos", "cov", "sds"))
                  + f" | {med('disp'):.3g} | "
                  + " | ".join(f"{best.count(x)}" if x in terms else "—" for x in ("pos", "cov", "sds")) + " |")
    md.append("\n方向成分：跨り始めた時点で隣のインスタンス（target）の近くにある曲線上の点について、"
              "その輪郭までの平均距離 f を各項の力がどれだけ減らすか（∇f・(−∇損失)、跨り始める前の最大 20 ステップの平均）"
              "の中央値。正なら target へ引き寄せている。実際の移動は f の 1 ステップあたりの減少（px）。")
    for c in CONDS:
        if c in curves:
            M = np.array(curves[c], float).mean(0)
            md.append(f"\n{c} (a) mean: " + " ".join(f"{it}:{v:.2f}" for it, v in zip(SAVED, M)
                                                       if it in (0, 20, 40, 60, 100, 200, 400, 1000, 2000)))
    md.append("\n跨っているストローク（真の初期配置 P[0]、全画像の合計）: " + str(init_straddle))
    (OUT / "attribution.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
