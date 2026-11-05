"""Task 6 evaluation: tangling and the main-table metrics of the 4 conditions.

  python tools/tangle_fix_eval.py gpu        Recognition (tools/swiftsketch_recognition.py,
                                             the main table's CLIP score) and DreamSim /
                                             MS-SSIM (~/sketch/eval/compute_xdog_perceptual_
                                             scores.py); run with CUDA_VISIBLE_DEVICES set.
  python tools/tangle_fix_eval.py summarize  everything else (CPU) and the tables.

Main-table recipe (outputs/main_v2, tools/summarize_main_v2.py):
  pairs CSV      tools/build_stage1_eval_inputs.py (input.png vs final_sketch.png, npz frame)
  F4, P4, R4,    tools/measure_edge_prf.py, sigma 4, TEED of tools/tangle_fix_teed.py
  line amount    (n_sketch_px = skeleton pixels)
  R_out, R_elem  summarize_main_v2.Reference / load, with the v2 condition's run as the
                 reference run (its meta.json, config.npy and the copied SAM 3 cache), and
                 the foreground of outputs/teacher_v2/inputs/<cls>/<sample>.npz
  tangling       (a) r2 d=6 (tools/tangle_common.py, EXCLUSIVE) on svg_logs (optimization
                 frame) at 0..400 by 20 and 500..2000 by 100; (a')_turn = (a) and turning
                 >= 3.0 rad; (a')_teed = (a) and u >= 0.2 with e = 4 px (task 5).
Differences: per image condition - v2, mean, SE, two-sided Wilcoxon (30 images; p is
for reference only).
Outputs: outputs/tangle_fix/analysis/
"""

from __future__ import annotations

import csv
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tangle_common  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink, load_reference  # noqa: E402
from tangle_common import (TEACHER, cache_dir_for, draw_contours, load_instances, parse_svg,  # noqa: E402
                           point_dists, sample_bezier, straddle)
from tangle_figures import opt_frame_image  # noqa: E402
sys.path.insert(0, str(ROOT))
from losses.geo_loss_tangle import assign_strokes, element_instances  # noqa: E402
from tangle_measure import fit_transform  # noqa: E402

tangle_common.EXCLUSIVE = True
F = ROOT / "outputs/tangle_fix"
RUNS = F / "runs"
A = F / "analysis"
TEED = F / "teed_refs/teed"
CONDS = ["v2", "cov_inst", "orient_init", "cov_orient"]
SAVED = list(range(0, 401, 20)) + list(range(500, 2001, 100))
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
EVAL = Path.home() / "sketch/eval"
SIGMA, MIN_PX = 4.0, 30
TURN_TH, TEED_E, TEED_TH = 3.0, 4, 0.2
METRICS = ["a_turn", "a_turn_qm", "a_r2", "a_teed", "F4", "P4", "R4", "R_out", "R_elem", "R_elem_inst", "R_empty_inst",
           "skel_px", "Recognition", "DreamSIM", "MS-SSIM"]
PASS = ROOT / "ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
BLIND_K, BLIND_SEED = 15, 20261105
COLORS = {"v2": "#2a78d6", "cov_inst": "#eb6834", "orient_init": "#1baf7a", "cov_orient": "#6250d6"}


def selection():
    return [l.split()[:2] for l in open(F / "selection.txt") if l.strip() and not l.startswith("#")]


def run_dir(c, cls, s):
    return RUNS / c / cls / s / f"{s}_16_strokes_{c}_s0"


def inputs():
    """Rebuilt every time (cheap), so that a partial set is never kept."""
    out = A / "eval_inputs"
    if True:
        rc = subprocess.run([PY, str(ROOT / "tools/build_stage1_eval_inputs.py"), "--runs", str(RUNS),
                             "--output-dir", str(out), "--conditions", *CONDS], cwd=ROOT).returncode
        if rc != 0:  # 1 = some runs incomplete (in progress); the complete ones are listed
            print(f"WARNING: build_stage1_eval_inputs returned {rc} (incomplete runs were skipped)")
    return out


def gpu(conds=None, steps=("rec", "per")):
    """GPU steps for the given conditions; tools/tangle_fix_eval_gpu.py calls it one
    (condition, step) at a time on a GPU it chose."""
    A.mkdir(parents=True, exist_ok=True)
    ins = A / "eval_inputs" if conds else inputs()
    for c in conds or CONDS:
        n_in = len(rows_of(ins / f"{c}.csv"))
        rec = A / f"recognition/{c}.csv"
        if "rec" in steps and (not rec.exists() or len(rows_of(rec)) != n_in):
            rec.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([QPY, str(ROOT / "tools/swiftsketch_recognition.py"), str(ins / f"{c}.csv"), str(rec)],
                           check=True, cwd=ROOT)
        per = A / f"perceptual/{c}.json"
        if "per" in steps and (not per.exists() or len(json.loads(per.read_text())["results"]) != n_in):
            per.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([QPY, "compute_xdog_perceptual_scores.py", "--input-csv", str(ins / f"{c}.csv"),
                            "--output", str(per), "--device", "cuda"], check=True, cwd=EVAL)


# ---------------------------------------------------------------- tangling
def tangle_metrics(cls, s, c, insts, E_dist):
    rd = run_dir(c, cls, s)
    fin_img = parse_svg(open(rd / "final_svg.svg").read())
    fin_opt = parse_svg(open(rd / "svg_logs/svg_iter2000.svg").read())
    Atr, resid, _ = fit_transform(fin_opt, fin_img)
    rows, final_flags = [], None
    for it in SAVED:
        cp = parse_svg(open(rd / f"svg_logs/svg_iter{it}.svg").read())
        pts = sample_bezier(cp)
        f, _ = straddle(insts, point_dists(insts, pts), 6)
        seg = np.diff(pts, axis=1)
        ang = np.arctan2(seg[..., 1], seg[..., 0])
        turn = np.abs(np.angle(np.exp(1j * np.diff(ang, axis=1)))).sum(axis=1)
        q = np.concatenate([pts, np.ones(pts.shape[:2] + (1,))], -1) @ Atr
        x = np.clip(np.rint(q[..., 0]).astype(int), 0, 511)
        y = np.clip(np.rint(q[..., 1]).astype(int), 0, 511)
        u = (E_dist[y, x] > TEED_E).mean(axis=1)
        ft, fe = f & (turn >= TURN_TH), f & (u >= TEED_TH)
        rows.append(dict(cond=c, cls=cls, sample=s, iter=it, a_r2=int(f.sum()), a_turn=int(ft.sum()), a_teed=int(fe.sum())))
        if it == 2000:
            final_flags = (f, ft, cp, Atr, turn)
    return rows, final_flags, resid


class Reference:
    """summarize_main_v2.Reference with the v2 condition's run as the reference run."""

    def __init__(self):
        self.cache = {}

    def __call__(self, cls, sample):
        if sample not in self.cache:
            run = run_dir("v2", cls, sample)
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            config = np.load(run / "config.npy", allow_pickle=True).item()
            masks = np.load(RUNS / "_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz")
            names = list(masks["names"])
            fg = np.load(TEACHER / f"inputs/{cls}/{sample}.npz", allow_pickle=True)["mask"] > 0
            outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
            near_outline = distance_transform_edt(~outline) <= SIGMA
            contours = {}
            for part in meta["effective_parts"]:
                if part["name"] == "outline" or part["name"] not in names:
                    continue
                mask = to_original(masks[f"mask_{names.index(part['name']):04d}"], config)
                edge = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
                contour = edge & ~near_outline
                if contour.sum() >= MIN_PX:
                    contours[part["name"]] = contour
            # instance level: 8-connected components of the element masks (optimization
            # frame, as losses/geo_loss_tangle.element_instances), each moved to the
            # original frame; empty = instance of an element with strokes that got no
            # stroke at init (assignment as in the loss: nearest contour to P0)
            info = json.loads((run / "tangle_info.json").read_text())
            opt_masks = {p["name"]: masks[f"mask_{names.index(p['name']):04d}"] > 0
                         for p in meta["effective_parts"] if p["name"] != "outline" and p["name"] in names}
            insts = element_instances(opt_masks)
            p0 = np.array([cp[0] for cp in info["initial_control_points"]])
            k = assign_strokes(insts, info["stroke_parts"], p0)
            with_strokes = {sp for sp in info["stroke_parts"] if sp != "outline"}
            inst_contours = []
            for i, it in enumerate(insts):
                mask = to_original(it["comp"], config)
                edge = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
                contour = edge & ~near_outline
                empty = it["part"] in with_strokes and not (k == i).any()
                inst_contours.append(dict(name=f"{it['part']}#{i}", contour=contour, empty=bool(empty),
                                          n_px=int(contour.sum()), counted=bool(contour.sum() >= MIN_PX)))
            self.cache[sample] = (outline, contours, inst_contours, len(insts))
        return self.cache[sample]


def rows_of(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize():
    A.mkdir(parents=True, exist_ok=True)
    ins = inputs()
    prf_csv = A / "edge_prf.csv"
    if True:  # rebuilt every time with the current inputs
        subprocess.run([PY, str(ROOT / "tools/measure_edge_prf.py"), "--inputs", str(ins), "--conditions", *CONDS,
                        "--teed", str(TEED), "--output", str(prf_csv)], check=True, cwd=ROOT)
    ref = Reference()
    per = {c: {} for c in CONDS}
    traj, finals, resids = [], {}, []
    for cls, s in selection():
        npz = np.load(TEACHER / f"data/{cls}/{s}.npz")
        insts = load_instances(cache_dir_for(cls, s), npz["mask"])
        E = load_reference(TEED, cls, s, (512, 512), 0.25)
        E_dist = distance_transform_edt(~E)
        for c in CONDS:
            if not (run_dir(c, cls, s) / "final_svg.svg").exists():
                continue
            rows, ff, resid = tangle_metrics(cls, s, c, insts, E_dist)
            resids.append(resid)
            traj += rows
            finals[(c, s)] = (cls, insts, ff)
            last = rows[-1]
            per[c][s] = dict(cls=cls, a_r2=last["a_r2"], a_turn=last["a_turn"], a_teed=last["a_teed"])
    for r in rows_of(prf_csv):
        if float(r["sigma"]) == 4.0 and r["sample_id"] in per.get(r["condition"], {}):
            per[r["condition"]][r["sample_id"]].update(F4=float(r["f_score"]), P4=float(r["precision"]),
                                                       R4=float(r["recall"]), skel_px=int(r["n_sketch_px"]))
    for c in CONDS:
        rec = A / f"recognition/{c}.csv"
        if rec.exists():
            for r in rows_of(rec):
                if r["sample_id"] in per[c]:
                    per[c][r["sample_id"]]["Recognition"] = float(r["recognition_score"])
        pj = A / f"perceptual/{c}.json"
        if pj.exists():
            for r in json.loads(pj.read_text())["results"]:
                if r["sample_id"] in per[c]:
                    per[c][r["sample_id"]].update(DreamSIM=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
        if (ins / f"{c}.csv").exists():
            for r in rows_of(ins / f"{c}.csv"):
                if r["sample_id"] not in per[c]:
                    continue
                outline, contours, inst_contours, _ = ref(r["class_name"], r["sample_id"])
                ink = load_ink(Path(r["sketch_image"]), INK_THRESHOLD, True)
                near = distance_transform_edt(~ink) <= SIGMA
                per[c][r["sample_id"]]["R_out"] = float((outline & near).sum() / outline.sum())
                per[c][r["sample_id"]]["R_elem"] = (st.mean(float((k & near).sum() / k.sum()) for k in contours.values())
                                                    if contours else float("nan"))
                rec_i = [(ic, float((ic["contour"] & near).sum() / ic["n_px"])) for ic in inst_contours if ic["counted"]]
                per[c][r["sample_id"]]["R_elem_inst"] = st.mean(v for _, v in rec_i) if rec_i else float("nan")
                emp = [v for ic, v in rec_i if ic["empty"]]
                per[c][r["sample_id"]]["R_empty_inst"] = st.mean(emp) if emp else float("nan")
                per[c][r["sample_id"]]["inst_recalls"] = {ic["name"]: v for ic, v in rec_i}
    extras(per, finals, ref)
    # per-image CSV
    flat = [dict(cond=c, sample=s, **v) for c in CONDS for s, v in per[c].items()]
    keys = ["cond", "sample", "cls", "gpu_model", "legs_strokes"] + METRICS
    with open(A / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(flat)
    with open(A / "trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(traj[0]))
        w.writeheader()
        w.writerows(traj)
    table(per)
    for name, keep in (("table_legs0.md", lambda v: v["legs_strokes"] == 0),
                       ("table_legs1.md", lambda v: v["legs_strokes"] > 0)):
        sub = {c: {s_: v for s_, v in per[c].items() if keep(per["v2"].get(s_, v))} for c in CONDS}
        table(sub, A / name)
    plot(traj)
    sheet(finals, per)
    blind(finals)
    print(f"transform fit residual max {max(resids):.2e}")
    print((A / "table.md").read_text())


def gpu_models():
    model_of = {l.split()[1]: l.split()[2] for l in open(PASS) if l.strip()}
    out = {}
    for c in (F / "claims").glob("*__*"):
        info = dict(kv.split("=", 1) for kv in (c / "info").read_text().split() if "=" in kv) if (c / "info").exists() else {}
        out[c.name] = info.get("model") or model_of.get(info.get("uuid"), "?")
    return out


def extras(per, finals, ref):
    """GPU model, leg-element strokes, turn distribution and its quantile-matched
    threshold, and the cov_inst empty-instance statistics."""
    models = gpu_models()
    LEG = {"legs", "paws", "toes", "feet"}
    for c in CONDS:
        for s_, v in per[c].items():
            v["gpu_model"] = models.get(f"{c}__{s_}", "?")
            info = json.loads((run_dir(c, v["cls"], s_) / "tangle_info.json").read_text())
            v["legs_strokes"] = sum(1 for p in info["stroke_parts"] if p in LEG)
    # turn of every stroke at iteration 2000
    turns = {c: np.concatenate([finals[(c, s_)][2][4] for s_ in per[c]]) for c in CONDS if per[c]}
    q0 = float((turns["v2"] < TURN_TH).mean()) if "v2" in turns else None
    md = ["| 条件 | ストローク | turn 中央値 (rad) | turn ≥ 3.0 の割合 | v2 と同じ分位点の閾値 (rad) | "
          "(a')_turn 本/画像 | 閾値を合わせた (a')_turn 本/画像 |", "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        if c not in turns:
            continue
        thr = float(np.quantile(turns[c], q0))
        for s_, v in per[c].items():
            f, _, _, _, turn = finals[(c, s_)][2]
            v["a_turn_qm"] = int((f & (turn >= thr)).sum())
        md.append(f"| {c} | {len(turns[c])} | {np.median(turns[c]):.2f} | {100 * (turns[c] >= TURN_TH).mean():.1f}% | "
                  f"{thr:.2f} | {st.mean(v['a_turn'] for v in per[c].values()):.2f} | "
                  f"{st.mean(v['a_turn_qm'] for v in per[c].values()):.2f} |")
    md.append(f"\n閾値を合わせた版：条件ごとに、全ストロークの turn の分布で v2 の 3.0 rad と同じ分位点"
              f"（v2 で turn < 3.0 の割合 {100 * q0:.1f}%）を閾値にして数え直したもの。"
              "曲がりが全体に変わっただけなら、この版では差が消える。")
    (A / "turn_distribution.md").write_text("\n".join(md) + "\n")
    # cov_inst: instances nobody pulls
    rows, n_img, n_inst, n_inst_counted, dropped, total, mismatch = [], 0, 0, 0, 0, 0, []
    for s_, v in per.get("cov_inst", {}).items():
        info = json.loads((run_dir("cov_inst", v["cls"], s_) / "tangle_info.json").read_text())
        _, _, inst_contours, n_insts = ref(v["cls"], s_)
        if n_insts != info["n_instances"]:
            mismatch.append((s_, n_insts, info["n_instances"]))
        emp = [ic for ic in inst_contours if ic["empty"]]
        n_img += bool(emp)
        n_inst += len(emp)
        n_inst_counted += sum(ic["counted"] for ic in emp)
        dropped += info["q_dropped"]
        total += info["q_total"]
        for ic in emp:
            r_v2 = per["v2"].get(s_, {}).get("inst_recalls", {}).get(ic["name"])
            r_ci = v.get("inst_recalls", {}).get(ic["name"])
            rows.append(dict(sample=s_, instance=ic["name"], contour_px=ic["n_px"], counted=ic["counted"],
                             recall_v2=r_v2, recall_cov_inst=r_ci))
    with open(A / "empty_instances.csv", "w", newline="") as f_:
        w = csv.DictWriter(f_, ["sample", "instance", "contour_px", "counted", "recall_v2", "recall_cov_inst"])
        w.writeheader()
        w.writerows(rows)
    paired_ = [(r["recall_cov_inst"] - r["recall_v2"]) for r in rows if r["recall_v2"] is not None and r["recall_cov_inst"] is not None]
    txt = [f"cov_inst で誰にも引かれないインスタンス（要素には本数があるが、そのインスタンスには 0 本）",
           f"- 画像：{n_img} / {len(per.get('cov_inst', {}))} 枚",
           f"- インスタンス：{n_inst}（構成要素の再現率の対象＝輪郭が外形から 4 px 以上離れた画素 30 以上：{n_inst_counted}）",
           f"- 損失の輪郭の画素のうち、項から外れた画素：{dropped} / {total}（{100 * dropped / max(total, 1):.1f}%）",
           f"- インスタンス数の照合（再構成 vs tangle_info）：不一致 {len(mismatch)} 枚 {mismatch[:5]}"]
    if len(paired_) >= 2:
        p_ = wilcoxon(paired_).pvalue if any(d != 0 for d in paired_) else 1.0
        txt.append(f"- そのインスタンスの輪郭の再現率（cov_inst − v2、インスタンス単位）：平均 {st.mean(paired_):+.3f}"
                   f"（± {st.stdev(paired_) / len(paired_) ** 0.5:.3f}、Wilcoxon p={p_:.3g}、n={len(paired_)}）"
                   f"；v2 {st.mean(r['recall_v2'] for r in rows if r['recall_v2'] is not None):.3f} → "
                   f"cov_inst {st.mean(r['recall_cov_inst'] for r in rows if r['recall_cov_inst'] is not None):.3f}")
    (A / "empty_instances.md").write_text("\n".join(txt) + "\n")


def blind(finals):
    """Blinded sheet: per condition up to BLIND_K strokes flagged by (a')_turn or (a) r2 at
    iteration 2000, mixed and shuffled; the key is written to a separate file."""
    rng = np.random.default_rng(BLIND_SEED)
    items = []
    for c in CONDS:
        cand = [(s_, k) for (cc, s_), (cls, insts, ff) in sorted(finals.items()) if cc == c
                for k in np.nonzero(ff[0] | ff[1])[0]]
        pick = rng.permutation(len(cand))[:BLIND_K]
        items += [(c,) + cand[i] for i in pick]
    order = rng.permutation(len(items))
    out = A / "blind"
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    T = 300
    key, rows_img = [], []
    for j, i in enumerate(order, 1):
        c, s_, k = items[i]
        cls, insts, (f, ft, cp, Atr, turn) = finals[(c, s_)]
        bid = f"b{j:02d}"
        key.append(dict(id=bid, cond=c, sample=s_, stroke=int(k), a_r2=bool(f[k]), a_turn=bool(ft[k]),
                        turn=float(turn[k])))
        img = opt_frame_image(Image.open(run_dir(c, cls, s_) / "input.png").convert("RGB"), Atr)
        cont = draw_contours(insts)
        pts = sample_bezier(cp, 64)
        p2 = Image.blend(cont, Image.new("RGB", cont.size, "white"), 0.3)
        ImageDraw.Draw(p2).line([tuple(p) for p in pts[k]], fill=(220, 20, 20), width=5)
        p3 = Image.blend(img, Image.new("RGB", img.size, "white"), 0.6)
        d3 = ImageDraw.Draw(p3)
        for kk in range(len(cp)):
            if kk != k:
                d3.line([tuple(p) for p in pts[kk]], fill=(0, 0, 0), width=2)
        d3.line([tuple(p) for p in pts[k]], fill=(220, 20, 20), width=5)
        row = Image.new("RGB", (3 * T, T + 22), "white")
        for q, im in enumerate((img, p2, p3)):
            row.paste(im.resize((T, T)), (q * T, 22))
        ImageDraw.Draw(row).text((4, 3), f"#{bid}  {cls}", fill=(0, 0, 0), font=font)
        rows_img.append(row)
    for p_ in range(0, len(rows_img), 10):
        page = Image.new("RGB", (3 * T, (T + 22) * 10), "white")
        for r_, im in enumerate(rows_img[p_:p_ + 10]):
            page.paste(im, (0, r_ * (T + 22)))
        page.save(out / f"page{p_ // 10 + 1}.png")
    with open(out / "judge_blind.csv", "w", newline="") as f_:
        w = csv.DictWriter(f_, ["id", "cls", "judgement", "note"])
        w.writeheader()
        w.writerows({"id": r["id"], "cls": finals[(r["cond"], r["sample"])][0], "judgement": "", "note": ""} for r in key)
    with open(out / "KEY_conditions_do_not_open_before_judging.csv", "w", newline="") as f_:
        w = csv.DictWriter(f_, list(key[0]))
        w.writeheader()
        w.writerows(key)


def table(per, path=None):
    common = sorted(set.intersection(*[set(per[c]) for c in CONDS])) if all(per[c] for c in CONDS) else []
    md = [f"画像 {len(common)} 枚（4 条件が揃ったもの）。値は画像の平均。差は 条件 − v2（± SE、Wilcoxon の p、n）。"
          "a_turn・a_r2・a_teed は反復 2000 での本数/画像。\n",
          "| 指標 | v2 | cov_inst | orient_init | cov_orient | cov_inst − v2 | orient_init − v2 | cov_orient − v2 |",
          "|---|---|---|---|---|---|---|---|"]
    rows = []
    for m in METRICS:
        vals = {}
        for c in CONDS:
            v = [per[c][s].get(m, float("nan")) for s in common]
            v = [x for x in v if x == x]
            vals[c] = st.mean(v) if v else float("nan")
        cells = []
        for c in CONDS[1:]:
            d = [per[c][s].get(m, float("nan")) - per["v2"][s].get(m, float("nan")) for s in common]
            d = [x for x in d if x == x]
            if len(d) >= 2:
                p = wilcoxon(d).pvalue if any(x != 0 for x in d) else 1.0
                mean, se = st.mean(d), st.stdev(d) / len(d) ** 0.5
                cells.append(f"{mean:+.3g} (± {se:.2g}, p={p:.3g}, n={len(d)})")
                rows.append(dict(metric=m, cond=c, mean_diff=mean, se=se, p=p, n=len(d)))
            else:
                cells.append("—")
        fmt = (lambda x: f"{x:.1f}") if m == "skel_px" else (lambda x: f"{x:.3f}")
        if not common:
            continue
        md.append(f"| {m} | " + " | ".join(fmt(vals[c]) for c in CONDS) + " | " + " | ".join(cells) + " |")
    (path or A / "table.md").write_text("\n".join(md) + "\n")
    if rows and path is None:
        with open(A / "diffs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def plot(traj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for ax, key, title in ((axes[0], "a_turn", "(a') tangles (turn >= 3.0)"), (axes[1], "a_r2", "(a) straddles (r2, d = 6)")):
        for c in CONDS:
            samples = sorted({r["sample"] for r in traj if r["cond"] == c})
            if not samples:
                continue
            M = np.array([[next(r[key] for r in traj if r["cond"] == c and r["sample"] == s and r["iter"] == it)
                           for it in SAVED] for s in samples], float)
            ax.plot(SAVED, M.mean(0), color=COLORS[c], lw=2.2, label=f"{c} ({len(samples)} images)")
        ax.axvline(400, color="#888", lw=1, ls="--")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("iteration")
        ax.set_ylabel("strokes per image (n = 16)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.suptitle("Tangling by iteration (mean of the images; dashed: geo weight starts decaying)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(A / "curve_tangle.png", dpi=130)
    plt.close(fig)


def sheet(finals, per):
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    T = 256
    rows = []
    for cls in ("lion", "elephant", "dog"):
        ss = [s for s, v in per["v2"].items() if v["cls"] == cls and all((c, s) in finals for c in CONDS)]
        ss.sort(key=lambda s: (-per["v2"][s]["a_turn"], -per["v2"][s]["a_r2"], s))
        for s in ss[:4]:
            row = Image.new("RGB", (T * 5, T + 22), "white")
            d = ImageDraw.Draw(row)
            cls_, insts, _ = finals[("v2", s)]
            inp = opt_frame_image(Image.open(run_dir("v2", cls, s) / "input.png").convert("RGB"),
                                  finals[("v2", s)][2][3])
            base = Image.blend(draw_contours(insts), Image.new("RGB", (512, 512), "white"), 0.75)
            row.paste(inp.resize((T, T)), (0, 22))
            d.text((4, 3), f"{s}  input | " + " | ".join(f"{c} ({per[c][s]['a_turn']}/{per[c][s]['a_r2']})" for c in CONDS),
                   fill=(0, 0, 0), font=font)
            for j, c in enumerate(CONDS, 1):
                f, ft, cp, _, _ = finals[(c, s)][2]
                im = base.copy()
                dr = ImageDraw.Draw(im)
                pts = sample_bezier(cp, 64)
                for k in sorted(range(len(cp)), key=lambda k: (ft[k], f[k])):
                    col = (220, 20, 20) if ft[k] else (240, 150, 150) if f[k] else (0, 0, 0)
                    dr.line([tuple(p) for p in pts[k]], fill=col, width=3 if f[k] else 2)
                row.paste(im.resize((T, T)), (T * j, 22))
            rows.append(row)
    if not rows:
        return
    out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    out.save(A / "contact_sheet.png")


if __name__ == "__main__":
    if sys.argv[1] == "gpu":
        gpu(sys.argv[2:3] or None, tuple(sys.argv[3:4]) or ("rec", "per"))
    elif sys.argv[1] == "inputs":
        inputs()
    else:
        summarize()
