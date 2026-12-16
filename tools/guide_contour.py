"""Guidance at the end of the generation toward the element contours, no training (the user's request of 12/16).

In the last k steps of the diffusion of (iii) 500 (t = k-1, ..., 0 of the 50; guidance 2.5, as ncond.generate_n),
the prediction x^0 is moved before the posterior x_{t-1} is made from it (the denoised_fn of p_sample): the
strokes are sampled at NPB points each (cubic Bezier, the 512 frame of the w5 images), and per contour pixel of a
group (the outline, and each element of the reference: the same SAM 3 masks as R_out / R_elem,
train_refine_stages.Reference) the distance d to the nearest stroke point; the loss is, per group, the mean of
max(0, d - TAU)^2 over its pixels with d <= RADIUS (far contours do not pull strokes), summed over the groups.
INNER gradient steps per diffusion step, each moving the control point with the largest gradient by s / INNER
px (the others in proportion): at most s px per diffusion step. Then the refinement of (iii) 500 and of F1 as
usual (F1's diffusion is (iii) 500's).

Configurations: base (no guidance), k<k>_s<s> for k in KS, s in STEPS_PX, and k<k>_s<s>_swap (the contours of the
next image of the same class in the list, the control for the masks of the evaluation).

Images
    tune     60 of the 120 training images of train_refine_stages (lists/train120.txt): per class and group
             (first, added) its first 5 -> OUT/lists/tune60.txt; k and s are chosen here
    heldout  opt120 (outputs/swiftsketch_eval/final/lists/opt120.txt = outputs/opt_compare/selection.txt): base,
             the chosen config and its swap

Generation: seed 0, per n the generator seeded with n (fixseed(0 * 1000 + n)), the images in list order in
batches of 24 (as train_refine_stages, but on the GPU: its own base, the same noise for every config).

Scores (mysketch_env_qwen): F4 (measure_edge_prf.py, sigma 4, TEED of the reference image), Recognition, R_out,
R_elem (train_refine_stages.recall); retention = mean(student) / mean(teacher V2 of train_refine_stages).

Choice (choose): among the configs with, for iii500 and F1 and each n, R_out retention >= base - 0.01,
Recognition >= base - 0.01 and F4 >= base - 0.0005 (not lower at 3 decimals), the one with the highest mean
R_elem retention gain (iii500 and F1, n = 16, 24, 32) -> OUT/choice.json, OUT/report_tune.md.

Time per image (timing, GPU): the 6 images of the ControlSketch timing (outputs/opt_compare/cs_timing/selection.txt)
with batch 1: SAM 3 run anew as tools/opt_timing_09.py (teacher_v2.sam3 into OUT/timing; its seconds include
loading SAM 3, as the 11/11 numbers), the contours from those masks, the diffusion with the guidance, the
refinement.

    tune_list | check | gen SET N CONFIG... | score SET N CONFIG... | choose | timing | report
OUT = outputs/swiftsketch_eval/guide_contour (GUIDE_OUT to change it).
"""

import csv
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

REPO = trs.REPO
OUT = Path(os.environ.get("GUIDE_OUT", trs.EV / "guide_contour"))
NS = (16, 24, 32)
KS = (3, 6, 11)
STEPS_PX = (0.5, 1.0, 2.0)
TAU = 4.0
RADIUS = 24.0
INNER = 10
NPB = 16
MAX_PTS = 1000
CANVAS = 512
SEED = 0
BATCH = 24
METHODS = ("raw_iii500", "iii500", "F1")
JUDGED = ("iii500", "F1")
METRICS = ("F4", "R_out", "R_elem", "Recognition")
TIMING_LIST = REPO / "outputs/opt_compare/cs_timing/selection.txt"


def tune_configs():
    return ["base"] + [f"k{k}_s{s:g}" for k in KS for s in STEPS_PX]


def parse_config(name):
    """'base' -> (0, 0.0, False); 'k6_s1' -> (6, 1.0, False); 'k6_s1_swap' -> (6, 1.0, True)"""
    if name == "base":
        return 0, 0.0, False
    parts = name.split("_")
    return int(parts[0][1:]), float(parts[1][1:]), parts[-1] == "swap"


def items(image_set):
    if image_set == "tune":
        return trs.rows_of(OUT / "lists/tune60.txt")
    return trs.items("heldout")


def ref_set(image_set):
    return "train" if image_set == "tune" else "heldout"


def tune_list():
    rows = trs.rows_of(trs.OUT / "lists/train120.txt")
    picks = json.loads((trs.OUT / "selection.json").read_text())["picks"]
    keep = [(c, f) for c in sorted(picks) for g in ("first", "added") for f in picks[c][g][:5]]
    assert all(r in [tuple(x) for x in rows] for r in keep) and len(keep) == 60
    path = OUT / "lists/tune60.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {f}\n" for c, f in keep))
    print(f"{len(keep)} -> {path}")
    return 0


def partner(rows):
    """index of the next image of the same class in the list (cyclic)"""
    out = []
    for i, (c, _) in enumerate(rows):
        same = [j for j, (cc, _) in enumerate(rows) if cc == c]
        out.append(same[(same.index(i) + 1) % len(same)])
    return out


# ---------------------------------------------------------------- contours and the guidance

def contour_points(outline, contours, max_pts=MAX_PTS):
    """[(m, 2) float32 array of pixel centres (x, y)] per group: the outline, then the elements"""
    groups = []
    for mask in [outline, *contours.values()]:
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], 1).astype(np.float32) + 0.5
        if len(pts) > max_pts:
            pts = pts[np.linspace(0, len(pts) - 1, max_pts).round().astype(int)]
        groups.append(pts)
    return groups


def bezier(px, m=NPB):
    """(B, n, 4, 2) control points -> (B, n * m, 2) points on the cubic curves"""
    import torch

    t = torch.linspace(0, 1, m, device=px.device, dtype=px.dtype)
    w = torch.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3], 1)
    return torch.einsum("mk,bnkd->bnmd", w, px).reshape(px.shape[0], -1, 2)


def contour_loss(points, groups, tau=TAU, radius=RADIUS):
    """points (P, 2), groups [(m, 2) tensors] -> sum over groups of mean max(0, d - tau)^2 over d <= radius"""
    import torch

    total = points.new_zeros(())
    for c in groups:
        d = torch.cdist(c, points).min(1).values
        near = d <= radius
        if near.any():
            total = total + (torch.relu(d[near] - tau) ** 2).mean()
    return total


def to_px(x, sf):
    return (x / sf + 1) / 2 * CANVAS


def from_px(px, sf):
    return (px / CANVAS * 2 - 1) * sf


def guide_px(px, targets, step_px, inner=INNER):
    """move the control points (B, n, 4, 2, px) toward the contours: inner steps of step_px / inner px for the
    control point with the largest gradient of each image"""
    import torch

    with torch.enable_grad():
        for _ in range(inner):
            px = px.detach().requires_grad_(True)
            pts = bezier(px)
            loss = sum(contour_loss(pts[b], targets[b]) for b in range(px.shape[0]))
            if not loss.requires_grad:
                break
            g, = torch.autograd.grad(loss, px)
            mx = g.norm(dim=-1).flatten(1).max(1).values.clamp_min(1e-12)
            px = px - (step_px / inner) * g / mx[:, None, None, None]
    return px.detach()


class Generator:
    def __init__(self):
        import torch

        sys.path.insert(0, str(trs.SS))
        os.chdir(trs.SS)
        from utils import dist_util

        dist_util.setup_dist(0)
        import diffusion.Loss_computation as loss_computation

        class NoLPIPS:
            def __init__(self, args):
                pass

        loss_computation.LPIPS = NoLPIPS
        from ncond.generate_n import Sampler, load

        spec = json.loads(trs.DIFFUSIONS["iii500"].read_text())
        f1 = json.loads(trs.EXTRA_SPEC["F1"].read_text())
        if Path(f1["diffusion"]) != Path(spec["diffusion"]) or Path(f1["refine"]) != trs.EXTRA_REFINE["iii500"][1]:
            raise SystemExit("F1's final.json is not (iii) 500's diffusion with the F1 refinement")
        self.torch = torch
        self.dev = dist_util.dev()
        self.sampler = Sampler(spec["diffusion"], spec["refine"], 2.5)
        self.refiners = {"iii500": self.sampler.refine, "F1": load(str(trs.EXTRA_REFINE["iii500"][1]))[1]}
        self.sf = self.sampler.args.scaling_factor
        self.guide_seconds = 0.0

    def sample(self, feats, n, k=0, step_px=0.0, targets=None):
        """as Sampler(feats, n, refine=False), the guidance in the steps t < k"""
        torch = self.torch
        d = self.sampler.diffusion
        bs = feats.shape[0]
        scale = torch.ones(bs, device=self.dev) * 2.5
        img = torch.randn(bs, n, 4, 2, device=self.dev)
        for i in range(d.num_timesteps - 1, -1, -1):
            t = torch.tensor([i] * bs, device=self.dev)
            fn = None
            if i < k and step_px > 0:
                def fn(x0, _targets=targets):
                    start = time.time()
                    out = from_px(guide_px(to_px(x0, self.sf), _targets, step_px), self.sf)
                    torch.cuda.synchronize()
                    self.guide_seconds += time.time() - start
                    return out
            with torch.no_grad():
                img = d.p_sample(self.sampler.model, img, t, clip_denoised=False, denoised_fn=fn,
                                 image_features=feats, scale=scale)["sample"]
        return img

    def refine(self, raw, feats):
        t0 = self.torch.zeros(raw.shape[0], dtype=self.torch.long, device=self.dev)
        with self.torch.no_grad():
            return {m: r(x=raw, timesteps=t0, image_features=feats) for m, r in self.refiners.items()}


def gen_dir(image_set, config, method):
    return OUT / "gen" / image_set / config / method


def targets_for(rows, reference, swap, device):
    import torch

    order = partner(rows) if swap else range(len(rows))
    out = []
    for j in order:
        c, f = rows[j]
        outline, contours = reference(c, Path(f).stem)
        out.append([torch.from_numpy(p).to(device) for p in contour_points(outline, contours)])
    return out


def gen(image_set, n, configs):
    g = Generator()
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, write_sketch
    from utils.fixseed import fixseed
    from swiftsketch_final_eval import redraw

    rows = items(image_set)
    reference = trs.Reference(ref_set(image_set))
    root = trs.data_root(ref_set(image_set))
    features = [sketch_utils.load_entry(str(root / c / f))[FEATURES_KEY] for c, f in rows]
    for config in configs:
        k, step_px, swap = parse_config(config)
        tag = f"n{n}_s{SEED}"
        if all((gen_dir(image_set, config, m) / c / Path(f).stem / f"{tag}_w5.png").exists()
               for m in METHODS for c, f in rows):
            continue
        targets = targets_for(rows, reference, swap, g.dev) if k else None
        fixseed(SEED * 1000 + n)
        g.guide_seconds = 0.0
        start = time.time()
        for b in range(0, len(rows), BATCH):
            feats = g.torch.stack(features[b:b + BATCH]).to(g.dev)
            raw = g.sample(feats, n, k, step_px, targets[b:b + BATCH] if targets else None)
            points = {"raw_iii500": raw, **g.refine(raw, feats)}
            for m in METHODS:
                for p, (c, f) in zip(points[m].cpu(), rows[b:b + BATCH]):
                    write_sketch(p, g.sampler.args, gen_dir(image_set, config, m) / c / Path(f).stem / f"{tag}.svg")
        for m in METHODS:
            redraw(gen_dir(image_set, config, m), rows, tag)
        log = OUT / "logs" / "gen_seconds.csv"
        new = not log.exists()
        with log.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["set", "config", "n", "images", "seconds", "guidance_seconds"])
            w.writerow([image_set, config, n, len(rows), round(time.time() - start, 2), round(g.guide_seconds, 2)])
        print(f"{image_set} {config} n={n}: {len(rows)} images, {time.time() - start:.1f} s "
              f"(guidance {g.guide_seconds:.1f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- scores

def score_path(image_set, config, n):
    return OUT / "scores" / image_set / config / f"per_image_n{n}.csv"


def score(image_set, n, configs):
    import swiftsketch_recognition_full as rf

    scorer = rf.scorer()
    rows = items(image_set)
    rs = ref_set(image_set)
    reference = trs.Reference(rs)
    tag = f"n{n}_s{SEED}_w5"
    for config in configs:
        path = score_path(image_set, config, n)
        if path.exists():
            continue
        out_rows = []
        for method in METHODS:
            gdir = gen_dir(image_set, config, method)
            sdir = gdir / "scores"
            sdir.mkdir(parents=True, exist_ok=True)
            with (sdir / f"{tag}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
                for c, name in rows:
                    s = Path(name).stem
                    w.writerow([trs.refs_dir(rs) / c / f"{s}.png", gdir / c / s / f"{tag}.png", c, n, s])
            prf = sdir / f"{tag}_edge_prf.csv"
            if not prf.exists():
                subprocess.run([trs.PY, str(REPO / "tools/measure_edge_prf.py"), "--inputs", str(sdir), "--conditions",
                                tag, "--teed", str(trs.refs_dir(rs) / "teed"), "--output", str(prf)], check=True,
                               cwd=REPO)
            f4 = {r["sample_id"]: float(r["f_score"]) for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0}
            for c, name in rows:
                s = Path(name).stem
                png = gdir / c / s / f"{tag}.png"
                prob = rf.probabilities(scorer, str(png))
                r_out, r_elem = trs.recall(reference, c, s, png)
                out_rows.append({"set": image_set, "config": config, "method": method, "n": n, "class": c,
                                 "sample": s, "F4": f4[s], "R_out": r_out, "R_elem": r_elem,
                                 "Recognition": float(prob[rf.class_index(scorer, c)])})
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"{image_set} {config} n={n}: " + " ".join(
            f"{m} {np.nanmean([r[m] for r in out_rows if r['method'] == 'F1']):.3f}" for m in METRICS), flush=True)
    return 0


def teacher_values(image_set, n):
    """{sample: {metric: value}} of the teacher V2 (train_refine_stages per_image_n<n>.csv)"""
    want = ref_set(image_set)
    return {r["sample"]: {m: float(r[m]) for m in METRICS}
            for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open())
            if r["set"] == want and r["method"] == "teacher_V2"}


def summary(image_set, config, n):
    """{method: {metric: retention (R_*), or mean (F4, Recognition)}} with the samples of the list"""
    rows = list(csv.DictReader(score_path(image_set, config, n).open()))
    teacher = teacher_values(image_set, n)
    out = {}
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        res = {}
        for m in METRICS:
            s = np.array([float(r[m]) for r in mine])
            if m in ("R_out", "R_elem"):
                t = np.array([teacher[r["sample"]][m] for r in mine])
                res[m] = trs.retention(s, t)
            else:
                res[m] = float(np.nanmean(s))
        out[method] = res
    return out


def admissible(base, cand, out_tol=0.01, rec_tol=0.01, f4_tol=0.0005):
    """base, cand: {n: {method: {metric: v}}}; True when no judged method at no n breaks a guard"""
    for n in base:
        for m in JUDGED:
            b, c = base[n][m], cand[n][m]
            if c["R_out"] < b["R_out"] - out_tol or c["Recognition"] < b["Recognition"] - rec_tol or \
                    c["F4"] < b["F4"] - f4_tol:
                return False
    return True


def gain(base, cand):
    return float(np.mean([cand[n][m]["R_elem"] - base[n][m]["R_elem"] for n in base for m in JUDGED]))


def pick(table):
    """table: {config: {n: {method: {metric}}}} with 'base' -> (best config or None, [(config, ok, gain)])"""
    base = table["base"]
    rank = [(c, admissible(base, v), gain(base, v)) for c, v in table.items() if c != "base"]
    ok = [r for r in rank if r[1]]
    return (max(ok, key=lambda r: r[2])[0] if ok else None), rank


def fmt_cell(base, cand, m):
    return f"{cand[m]:.3f}（{cand[m] - base[m]:+.3f}）"


def choose():
    table = {c: {n: summary("tune", c, n) for n in NS} for c in tune_configs()}
    best, rank = pick(table)
    (OUT / "choice.json").write_text(json.dumps({"chosen": best, "rank": rank}, indent=1) + "\n")
    lines = ["# k と s の選び方（学習画像 60 枚、`lists/tune60.txt`）", "",
             "tools/guide_contour.py choose。各値は R_out・R_elem は教師 V2 に対する保持率、F4・Recognition は平均。"
             "括弧は base（ガイダンスなし、同じ乱数）との差。",
             "選ぶ条件：iii500・F1 の n = 16・24・32 のすべてで、外形の保持率が base − 0.01 以上、Recognition が "
             "base − 0.01 以上、F4 が base − 0.0005 以上。その中で R_elem の保持率の上がり幅（iii500・F1・n 3 つの平均）"
             "が最大のもの。", "", f"選んだもの：**{best}**", "",
             "| config | 条件を満たす | R_elem の上がり幅 |", "|---|---|---|"]
    lines += [f"| {c} | {'○' if ok else '×'} | {g:+.4f} |" for c, ok, g in sorted(rank, key=lambda r: -r[2])]
    for n in NS:
        lines += ["", f"## n = {n}", "", "| config | method | " + " | ".join(METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
        for c in tune_configs():
            for m in METHODS:
                lines.append(f"| {c} | {m} | " + " | ".join(fmt_cell(table['base'][n][m], table[c][n][m], x)
                                                         for x in METRICS) + " |")
    (OUT / "report_tune.md").write_text("\n".join(lines) + "\n")
    print(f"chosen {best}")
    return 0


# ---------------------------------------------------------------- check (GPU)

def check():
    import torch

    lines = ["# guide_contour の確かめ", ""]
    g = Generator()
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY
    from utils.fixseed import fixseed

    rows = items("tune")[:8]
    reference = trs.Reference("train")
    feats = torch.stack([sketch_utils.load_entry(str(trs.data_root("train") / c / f))[FEATURES_KEY]
                         for c, f in rows]).to(g.dev)
    # 1. the loop without guidance is Sampler(refine=False)
    fixseed(16)
    a = g.sampler(feats, 16, refine=False)
    fixseed(16)
    b = g.sample(feats, 16)
    lines.append(f"- ガイダンスなしの自前のループと Sampler の出力の差の最大：{(a - b).abs().max().item():.2e}")
    # 2. the 512 frame: the curve points of the base fall on the ink of its w5 image
    from measure_edge_prf import INK_THRESHOLD, load_ink
    from ncond.generate_n import write_sketch
    from scipy.ndimage import distance_transform_edt
    from swiftsketch_final_eval import redraw

    tmp = OUT / "check"
    on = []
    for p, (c, f) in zip(a.cpu(), rows):
        write_sketch(p, g.sampler.args, tmp / c / Path(f).stem / "n16_s0.svg")
    redraw(tmp, rows, "n16_s0")
    pts = bezier(to_px(a, g.sf)).cpu().numpy()
    for i, (c, f) in enumerate(rows):
        png = tmp / c / Path(f).stem / "n16_s0_w5.png"
        thick = load_ink(png, INK_THRESHOLD, False)
        skel = distance_transform_edt(~load_ink(png, INK_THRESHOLD, True)) <= 1.5
        xy = np.clip(np.floor(pts[i]).astype(int), 0, CANVAS - 1)
        on.append((thick[xy[:, 1], xy[:, 0]].mean(), skel[xy[:, 1], xy[:, 0]].mean()))
    on = np.array(on)
    lines.append(f"- 線の上の点が w5 の画像の太いインクに乗る割合：平均 {on[:, 0].mean():.3f}、最小 {on[:, 0].min():.3f}；"
                 f"評価の中心線（load_ink の細線化）から 1.5 px 以内の割合：平均 {on[:, 1].mean():.3f}、最小 "
                 f"{on[:, 1].min():.3f}（座標の向きと縮尺の確かめ）")
    # 3. the guidance lowers the loss and moves at most k * s px
    targets = targets_for(rows, reference, False, g.dev)
    px = to_px(a, g.sf)
    before = [contour_loss(bezier(px)[i], targets[i]).item() for i in range(len(rows))]
    moved = guide_px(px, targets, 1.0)
    after = [contour_loss(bezier(moved)[i], targets[i]).item() for i in range(len(rows))]
    lines.append(f"- 1 回のガイダンス（s = 1 px）で損失が下がった画像：{sum(x < y for x, y in zip(after, before))} / "
                 f"{len(rows)}（平均 {np.mean(before):.2f} → {np.mean(after):.2f}）、制御点の移動の最大 "
                 f"{(moved - px).norm(dim=-1).max().item():.3f} px")
    fixseed(16)
    k11 = g.sample(feats, 16, 11, 2.0, targets)
    lines.append(f"- k = 11・s = 2 の生成で base から動いた制御点の最大：{(to_px(k11, g.sf) - px).norm(dim=-1).max().item():.1f} px"
                 "（ガイダンスの後のステップのノイズと予測の変化も含む）")
    # 4. the swap partners
    full = items("tune")
    pr = partner(full)
    lines.append(f"- swap の相手：同じクラス {all(full[i][0] == full[j][0] for i, j in enumerate(pr))}、"
                 f"自分自身なし {all(i != j for i, j in enumerate(pr))}")
    shutil.rmtree(tmp, ignore_errors=True)
    (OUT / "check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------- timing (GPU)

def timing():
    """SAM 3 anew, the contours from its masks, the guided diffusion and the refinement, batch 1"""
    import torch

    choice = json.loads((OUT / "choice.json").read_text())["chosen"]
    k, step_px, _ = parse_config(choice)
    rows = trs.rows_of(TIMING_LIST)
    tdir = OUT / "timing"
    import teacher_v2

    teacher_v2.OUT = tdir
    sam3_seconds = {}
    for c, f in rows:
        src = trs.OPT / "inputs" / c / f
        dst = tdir / "inputs" / c / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        js = tdir / "sam3" / c / f"{Path(f).stem}.json"
        if not js.exists():
            cwd = os.getcwd()
            teacher_v2.sam3(c, str(dst))
            os.chdir(cwd)
        sam3_seconds[Path(f).stem] = json.loads(js.read_text())["seconds"]
    g = Generator()
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY
    from utils.fixseed import fixseed
    import swiftsketch_final_summary as summary
    from make_review_c2c3_figure import to_original
    from scipy.ndimage import binary_erosion, distance_transform_edt

    out = []
    for c, f in rows:
        stem = Path(f).stem
        info = json.loads((tdir / "sam3" / c / f"{stem}.json").read_text())
        start = time.time()
        mask = trs.npz_mask("heldout", c, stem)
        fg = mask > 0
        outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
        near_outline = distance_transform_edt(~outline) <= summary.SIGMA
        masks = np.load(tdir / "runs/_semantic_cache" / info["cache_hash"] / f"masks_{info['segmentation_key']}.npz")
        names = list(masks["names"])
        config = summary.reframe(mask)
        contours = {}
        for name in info["n_strokes_n16"]:
            if name in names:
                m = to_original(masks[f"mask_{names.index(name):04d}"], config)
                edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
                cont = edge & ~near_outline
                if cont.sum() >= summary.MIN_PX:
                    contours[name] = cont
        targets = [[torch.from_numpy(p).to(g.dev) for p in contour_points(outline, contours)]]
        t_contour = time.time() - start
        ref_outline, ref_contours = trs.Reference("heldout")(c, stem)
        same = bool(np.array_equal(ref_outline, outline) and sorted(ref_contours) == sorted(contours) and
                    all(np.array_equal(ref_contours[x], contours[x]) for x in contours))
        feats = sketch_utils.load_entry(str(trs.data_root("heldout") / c / f))[FEATURES_KEY][None].to(g.dev)
        for n in NS:
            fixseed(SEED * 1000 + n)
            g.guide_seconds = 0.0
            torch.cuda.synchronize()
            s0 = time.time()
            raw = g.sample(feats, n, k, step_px, targets)
            torch.cuda.synchronize()
            s1 = time.time()
            g.refine(raw, feats)
            torch.cuda.synchronize()
            s2 = time.time()
            out.append({"sample": stem, "n": n, "sam3": sam3_seconds[stem], "contours": round(t_contour, 3),
                        "diffusion_with_guidance": round(s1 - s0, 3), "guidance": round(g.guide_seconds, 3),
                        "refine": round(s2 - s1, 3), "masks_equal_reference": same,
                        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i",
                                               os.environ.get("CUDA_VISIBLE_DEVICES", "0")],
                                              capture_output=True, text=True).stdout.strip()})
            print(out[-1], flush=True)
    with (OUT / "timing.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return 0


# ---------------------------------------------------------------- report

def report():
    choice = json.loads((OUT / "choice.json").read_text())["chosen"]
    configs = ["base", choice, f"{choice}_swap"]
    lines = ["# 仕上げの段階で構成要素の輪郭に寄せるガイダンス：取り分けの 120 枚（opt120）", "",
             f"tools/guide_contour.py。学習画像 60 枚で選んだ {choice}（{OUT.relative_to(REPO)}/report_tune.md）。"
             "swap は同じクラスの別の画像（リストで次の画像）の輪郭で寄せた対照。R_out・R_elem は教師 V2 に対する"
             "保持率、F4・Recognition は平均。括弧は base との差。", ""]
    for n in NS:
        lines += [f"## n = {n}", "", "| config | method | " + " | ".join(METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
        tab = {c: summary("heldout", c, n) for c in configs}
        for c in configs:
            for m in METHODS:
                lines.append(f"| {c} | {m} | " + " | ".join(fmt_cell(tab['base'][m], tab[c][m], x)
                                                         for x in METRICS) + " |")
        lines.append("")
    if (OUT / "timing.csv").exists():
        rows = list(csv.DictReader((OUT / "timing.csv").open()))
        lines += ["## 1 枚あたりの時間（秒、batch 1、`timing.csv`）", "",
                  f"GPU {rows[0]['gpu']}、{len({r['sample'] for r in rows})} 枚 × n 3 つ。SAM 3 は 11/11 と同じ測り方"
                  "（SAM 3 の読み込みを含む、1 枚 1 回）。", "",
                  "| n | SAM 3（中央値） | 輪郭 | 拡散＋ガイダンス | うちガイダンス | 精製 | 合計（中央値） |",
                  "|---|---|---|---|---|---|---|"]
        for n in NS:
            rr = [r for r in rows if int(r["n"]) == n]
            med = {k: st.median(float(r[k]) for r in rr) for k in ("sam3", "contours", "diffusion_with_guidance",
                                                                    "guidance", "refine")}
            total = st.median(float(r["sam3"]) + float(r["contours"]) + float(r["diffusion_with_guidance"]) +
                              float(r["refine"]) for r in rr)
            lines.append(f"| {n} | {med['sam3']:.1f} | {med['contours']:.2f} | {med['diffusion_with_guidance']:.2f} | "
                         f"{med['guidance']:.2f} | {med['refine']:.3f} | {total:.1f} |")
        lines.append(f"\n新しい SAM 3 のマスクが評価の参照と一致した画像："
                     f"{len({r['sample'] for r in rows if r['masks_equal_reference'] == 'True'})} / "
                     f"{len({r['sample'] for r in rows})}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report.md")
    return 0


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "tune_list":
        return tune_list()
    if cmd == "check":
        return check()
    if cmd == "gen":
        return gen(args[0], int(args[1]), args[2:])
    if cmd == "score":
        return score(args[0], int(args[1]), args[2:])
    if cmd == "choose":
        return choose()
    if cmd == "timing":
        return timing()
    if cmd == "report":
        return report()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
