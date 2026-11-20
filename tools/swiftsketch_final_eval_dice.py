"""Final evaluation of the contour-term runs (outputs/swiftsketch_runs_dice, tools/swiftsketch_pipeline_dice.py:
D1 = (iii) 500 + lambda L_comp, D2 = (iii) 500 + lambda L_dice in the diffusion training, the refinement as (iii) 500),
the same as tools/swiftsketch_final_eval_combo.py (the hold-out 600 and unseen40, n = 16 / 24 / 32, seeds 0 / 1 / 2,
guidance 2.5, batch 24, w5; the same lists; Recognition with OpenCLIP ViT-H/14 for reference).
OUT = outputs/swiftsketch_eval/final_dice.

    worker    (CUDA_VISIBLE_DEVICES = uuid) jobs gen.<cond>.<set>.<seed>; when every gen job is done, the job
              vith: ViT-H/14 of the w5 sketches of D1 and D2 -> OUT/vith/recognition_h14.csv (the other conditions'
              from final_clip/vith)
    sched     as the earlier evaluations, at most 10 GPUs with my other jobs
              (tools/swiftsketch_train_sched_dice.other_gpus), at most 4 workers; then summary. A failure is written
              to OUT/sched.events (FAILED / SUMMARY failed) and a crash of the scheduler to OUT/sched.out.
    summary   OUT/summary/: report.md with (ii) 500, (iii) 500, alpha = 1, D1, D2 and the paired comparisons
              D1 - (iii) 500, D2 - (iii) 500, D1 - alpha = 1, D2 - alpha = 1 (per image mean over the seeds;
              mean +- SE, Wilcoxon p): 0. all metrics over n, 1. Recognition (ViT-L/14) and (ViT-H/14), 2. F4, P4,
              R4, DreamSim, MS-SSIM, R_out, R_elem and R_elem at 2 px (R_elem2: the same element contours, a contour
              pixel counted within 2 px of the ink instead of 4), 3. the 10 (class, element) of final_3000,
              4. unseen40, 5. opt120; figure_examples.png (2 hold-out images per class, n 16, seed 0);
              r_elem2.csv (R_elem2 of every w5 sketch of the compared conditions and of V2 / ControlSketch)
    The values of (ii) / (iii) 500 come from final_3000, alpha = 1 from final_wpoints, V2 / ControlSketch (opt120)
    from final; R_elem2 is computed here for all of them from their w5 sketches.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_final_eval_dice.py worker
       setsid nohup python tools/swiftsketch_final_eval_dice.py sched >> OUT/sched.out 2>&1 < /dev/null &
       python tools/swiftsketch_final_eval_dice.py summary
"""

import csv
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_final_eval_3000 as e3  # noqa: E402
import swiftsketch_train_sched_dice as tw  # noqa: E402

base = e3.base
base.RUNS = tw.RUNS
base.MODELS = tuple(tw.CONDS)
OUT = tw.EVAL_OUT
CL = base.EV / "final_clip"
WP = base.EV / "final_wpoints"
A1 = "cond_iii_a1_d4_stroke0.5_norm"
e3.OUT = OUT  # e3.Ctx, e3.score_one and e3.element_one read it
E3_OUT = base.EV / "final_3000"
OLD = base.EV / "final"
SEEDS, NS, METRICS = e3.SEEDS, e3.NS, e3.METRICS
D1, D2 = tw.CONDS
LABEL = {D1: "D1（(iii) 500＋λ L_comp）", D2: "D2（(iii) 500＋λ L_dice）"}
# (m, reference): m - reference
PAIRS = ((D1, "iii500"), (D2, "iii500"), (D1, "a1"), (D2, "a1"))
SIGMA2 = 2.0
MAX_WORKERS = 4
_DO = base.do


def _do(ctx, job):
    """gen jobs read from the right (gen.<model>.<image set>.<seed>), as the earlier evaluations"""
    if job.startswith("gen."):
        model, image_set, seed = job[len("gen."):].rsplit(".", 2)
        return base.gen(ctx, model, image_set, int(seed))
    return _DO(ctx, job)


base.do = _do

# the gen outputs of every compared condition: (label key, method, gen root)
COMPARED = (("ii500", "cond_ii", E3_OUT / "gen"), ("iii500", "cond_iii", E3_OUT / "gen"), ("a1", A1, WP / "gen"),
            (D1, D1, OUT / "gen"), (D2, D2, OUT / "gen"))
_JOBS = e3.Ctx.jobs


def _jobs(self):
    jobs = _JOBS(self)
    gens = [j for j in jobs if j.startswith("gen.")]
    if all((OUT / "marks" / f"{j}.done").exists() for j in gens):
        jobs = jobs + ["vith"]
    return jobs


e3.Ctx.jobs = _jobs


def vith(ctx):
    """ViT-H/14 of the new conditions only (the others were scored in final_clip/vith)"""
    import recognition_openclip as ro

    rows = []
    for m in base.MODELS:
        for image_set in ("heldout", "unseen40"):
            for c, f in base.rows_of(ctx.list(image_set)):
                sample = Path(f).stem
                for seed in SEEDS:
                    for n in NS:
                        path = OUT / "gen" / m / image_set / f"s{seed}" / c / sample / f"n{n}_s{seed}_w5.png"
                        if not path.exists():
                            raise SystemExit(f"{path} missing")
                        rows.append({"key": m, "method": m, "set": image_set, "seed": seed, "n": n, "class": c,
                                     "sample": sample, "sketch_image": str(path)})
    others = base.other_users_on(os.environ["CUDA_VISIBLE_DEVICES"])
    if others:
        base.log(f"YIELD other users on the GPU: {others}")
        sys.exit(base.YIELD)
    scorer = ro.Scorer()
    scores = []
    for s in range(0, len(rows), 2048):  # the GPU checked between chunks
        scores += scorer.score([(r["sketch_image"], r["class"]) for r in rows[s:s + 2048]])
        others = base.other_users_on(os.environ["CUDA_VISIBLE_DEVICES"])
        if others:
            base.log(f"YIELD other users on the GPU: {others}")
            sys.exit(base.YIELD)
    out = OUT / "vith"
    out.mkdir(exist_ok=True)
    e3.write_csv(out / "recognition_h14.csv", [{**r, "recognition_h14": v} for r, v in zip(rows, scores)])


_DO2 = base.do


def _do2(ctx, job):
    if job == "vith":
        return vith(ctx)
    return _DO2(ctx, job)


base.do = _do2


def sched():
    ctx = e3.Ctx()
    for d in ("marks", "claims", "workers", "failed"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    def event(msg):
        with (OUT / "sched.events").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")

    def gone(record):
        text = tw.t3.ssh(record["host"], f"ps -o cmd= -p {record['pid']}; true")
        return None if text is None else "swiftsketch_final_eval" not in text

    t3 = tw.t3
    pool_all = t3.rows_of(t3.POOL)
    streak = {u: 0 for _, u in pool_all}
    launched = {}
    last = None
    while True:
        if (OUT / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        skip = tw.excluded_now()  # tw.EXCLUDE (outputs/swiftsketch_runs_dice/excluded_hosts.txt), read at every scan
        pool = [r for r in pool_all if r[0] not in skip]
        hosts = sorted({h for h, _ in pool})
        if skip != last:
            for h, u in pool_all:
                if h in skip:
                    streak[u] = 0
            event(f"{'START ' + str(list(base.MODELS)) + ' ' if last is None else ''}pool {len(pool)} GPUs on {hosts} "
                  f"(excluded hosts {sorted(skip)}), max {MAX_WORKERS} workers, {tw.TOTAL} with my other jobs")
            last = skip
        workers = {}
        for path in (OUT / "workers").glob("*.json"):
            try:  # a worker removes its own record when it exits
                record = json.loads(path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if gone(record):
                path.unlink(missing_ok=True)
                event(f"WORKER_GONE {record['host']} {record['gpu']}")
            else:
                workers[record["gpu"]] = record
        for claim in (OUT / "claims").iterdir():
            who = claim / "who.json"
            try:
                record = json.loads(who.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if gone(record):
                shutil.rmtree(claim, ignore_errors=True)
                event(f"CLAIM_RELEASED {claim.name}")
        launched = {u: t for u, t in launched.items() if u not in workers and time.time() - t < 600}
        done = {j for j in ctx.jobs() if (OUT / "marks" / f"{j}.done").exists()}
        failed = {p.name for p in (OUT / "failed").iterdir()}
        left = [j for j in ctx.jobs() if j not in done and j not in failed]
        if not left and not workers:
            if failed:
                event(f"FAILED jobs {sorted(failed)}; scheduler exits")
                return 1
            event("ALL_DONE; summary")
            with (OUT / "summary.log").open("a") as f:
                rc = subprocess.run([base.PY, "tools/swiftsketch_final_eval_dice.py", "summary"], cwd=REPO,
                                    stdout=f, stderr=f).returncode
            event(f"SUMMARY {'done' if rc == 0 else f'failed ({rc})'}; scheduler exits")
            return rc
        ready = left if "prep" in done else [j for j in left if j == "prep"]
        others = tw.other_gpus("eval")
        cap = max(0, min(MAX_WORKERS, tw.TOTAL - others))
        gpus = t3.base.scan(hosts)
        rank = {u: next((r for k, r in t3.base.RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        busy = set(workers) | set(launched)
        free = sorted((u for _, u in pool if streak[u] >= 2 and u not in busy), key=lambda u: rank[u])
        while free and len(busy) < min(cap, len(ready)):
            uuid = free.pop(0)
            host = gpus[uuid][0]
            t3.ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_final_eval_dice.py "
                         f"worker >> {OUT}/worker_{host}_{uuid[:12]}.log 2>&1 < /dev/null &", timeout=30)
            launched[uuid] = time.time()
            busy.add(uuid)
            streak[uuid] = 0
            event(f"WORKER_START {host} {uuid} {gpus[uuid][1]} (workers {len(busy)}/{cap}, my other GPUs {others}, "
                  f"jobs left {len(ready)})")
        with (OUT / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} workers={len(busy)} done={len(done)}/{len(ctx.jobs())} "
                    f"left={len(left)} failed={len(failed)} others={others} cap={cap} free_now={free_now}\n")
        time.sleep(tw.base.INTERVAL)


def read_index(path, methods, rename=None):
    """{(method, set, seed, n, width, sample): {metric: value}}"""
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["method"] in methods:
                m = (rename or {}).get(r["method"], r["method"])
                out[(m, r["set"], int(r["seed"]), int(r["n"]), r["width"], r["sample"])] = {
                    k: float(r[k]) if r[k] not in ("", "nan") else float("nan") for k in METRICS}
    return out


def read_sketches(path, methods, rename=None):
    """{(method, set, seed, n, "w5", sample): (class, sketch)} of the w5 rows"""
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["method"] in methods and r["width"] == "w5":
                m = (rename or {}).get(r["method"], r["method"])
                out[(m, r["set"], int(r["seed"]), int(r["n"]), "w5", r["sample"])] = (r["class"], r["sketch"])
    return out


_REFS = {}


def r_elem2_one(item):
    """(key, class, sketch) -> (key, R_elem at SIGMA2 px): the element contours of R_elem, recall within SIGMA2 px"""
    from scipy.ndimage import distance_transform_edt

    import summarize_main_v2
    import swiftsketch_final_summary as fs
    from measure_edge_prf import INK_THRESHOLD, load_ink

    key, cls, sketch = item
    image_set = "unseen40" if key[1] == "unseen40" else "heldout"
    if image_set not in _REFS:
        _REFS[image_set] = fs.HeldoutReference() if image_set == "heldout" else summarize_main_v2.Reference()
    _, contours = _REFS[image_set](cls, key[5])
    if not contours:
        return key, float("nan")
    ink = load_ink(Path(sketch), INK_THRESHOLD, True)
    near = distance_transform_edt(~ink) <= SIGMA2
    return key, st.mean(float((c & near).sum() / c.sum()) for c in contours.values())


def summary():
    import numpy as np

    import swiftsketch_final_summary as fs

    out = OUT / "summary"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, seed, n, w) for m in base.MODELS for s in ("heldout", "unseen40") for seed in SEEDS for n in NS
            for w in ("w5", "orig")]
    with ProcessPoolExecutor(8) as ex:
        records = [r for rows in ex.map(e3.score_one, jobs) for r in rows]
    cols = ("method", "set", "seed", "n", "width", "class", "sample", *fs.METRICS, "sketch")
    e3.write_csv(out / "per_image.csv", [{k: r[k] for k in cols} for r in records])
    full = {(r["method"], r["set"], r["seed"], r["n"], r["width"], r["sample"]): r for r in records}
    index = {k: {m: r[m] for m in METRICS} for k, r in full.items()}
    sketches = {k: (r["class"], r["sketch"]) for k, r in full.items() if k[4] == "w5"}
    for path, methods, rename in ((E3_OUT / "summary/per_image.csv", ("cond_iii", "cond_ii"), {"cond_iii": "iii500", "cond_ii": "ii500"}),
                                  (OLD / "summary/per_image.csv", ("V2", "CS"), None),
                                  (WP / "summary/per_image.csv", (A1,), {A1: "a1"})):
        index.update(read_index(path, methods, rename))
        sketches.update(read_sketches(path, methods, rename))
    shown = ("ii500", "iii500", "a1", D1, D2)
    # R_elem at 2 px from the w5 sketches
    todo = [(k, c, sk) for k, (c, sk) in sketches.items() if k[0] in (*shown, "V2", "CS")]
    with ProcessPoolExecutor(8) as ex:
        r2 = dict(ex.map(r_elem2_one, todo, chunksize=64))
    e3.write_csv(out / "r_elem2.csv", [{"method": k[0], "set": k[1], "seed": k[2], "n": k[3], "width": k[4], "sample": k[5],
                                       "class": sketches[k][0], "R_elem2": v, "sketch": sketches[k][1]} for k, v in r2.items()])
    for k, v in r2.items():
        index[k]["R_elem2"] = v
    h14 = {}
    for path in (CL / "vith/recognition_h14.csv", OUT / "vith/recognition_h14.csv"):
        for r in csv.DictReader(path.open()):
            h14[(r["key"], r["set"], int(r["seed"]), int(r["n"]), "w5", r["sample"])] = float(r["recognition_h14"])
    for k, v in h14.items():
        if k in index:
            index[k]["Recognition_H14"] = v
        elif k[0] in shown:
            raise SystemExit(f"ViT-H/14 score without the other metrics: {k}")
    lists = {s: base.rows_of(OUT / "lists" / f"{s}.txt") for s in ("heldout", "unseen40", "opt120")}
    gs = fs.groups(lists)
    names = {"ii500": "(ii) 500", "iii500": "(iii) 500", "a1": "α = 1（(iii) 500＋重み付き L_points）", **LABEL}
    short = {"ii500": "(ii) 500", "iii500": "(iii) 500", "a1": "α = 1", D1: "D1", D2: "D2"}
    pairs = list(PAIRS)
    pname = {p: f"{short[p[0]]} − {short[p[1]]}" for p in pairs}
    mnames = {"F4": "F4", "P4": "P4", "R4": "R4", "Recognition": "Recognition（ViT-L/14、評価）",
              "Recognition_H14": "Recognition（ViT-H/14、参考）", "DreamSim": "DreamSim（小さいほど良い）",
              "MS-SSIM": "MS-SSIM", "R_out": "外形の再現率", "R_elem": "構成要素の再現率（4 px）",
              "R_elem2": "構成要素の再現率（2 px）"}
    metrics = ("Recognition", "Recognition_H14", "F4", "P4", "R4", "DreamSim", "MS-SSIM", "R_out", "R_elem", "R_elem2")
    opt_metrics = (*METRICS, "R_elem2")

    def per_image(m, image_set, seeds, n, samples, metric, width="w5"):
        return {s: fs.mean_ok([index[(m, image_set, seed, n, width, s)][metric] for seed in seeds]) for s in samples}

    main_rows = []
    for g, (image_set, samples) in gs.items():
        if g == "opt120":
            continue
        for width in ("w5", "orig"):
            for n in NS:
                for m in base.MODELS:
                    row = {"group": g, "images": len(samples), "width": width, "n": n, "method": m}
                    for metric in fs.METRICS:
                        means = [fs.mean_ok([full[(m, image_set, seed, n, width, s)][metric] for s in samples])
                                 for seed in SEEDS]
                        row[metric] = fs.fmt(st.mean(means), metric)
                        row[metric + "_sd"] = fs.fmt(st.stdev(means), metric)
                    main_rows.append(row)
    e3.write_csv(out / "main_table.csv", main_rows)

    def compare_row(image_set, n, metric, vals):
        row = {"set": image_set, "n": n, "metric": metric, "images": len(next(iter(vals.values()))),
               **{names[m]: fs.mean_ok(vals[m].values()) for m in shown}}
        for p in pairs:
            d, se, p_ = fs.compare(vals[p[0]], vals[p[1]])[:3]
            row[pname[p]], row[f"se {pname[p]}"], row[f"p {pname[p]}"] = d, se, p_
        return row

    comp, unseen = [], []
    for image_set, rows_out in (("heldout", comp), ("unseen40", unseen)):
        samples = gs[image_set][1]
        for metric in metrics:
            for n in NS:
                rows_out.append(compare_row(image_set, n, metric,
                                            {m: per_image(m, image_set, SEEDS, n, samples, metric) for m in shown}))
            rows_out.append(compare_row(image_set, "all", metric, {m: {s: st.mean(
                per_image(m, image_set, SEEDS, n, [s], metric)[s] for n in NS) for s in samples} for m in shown}))
    e3.write_csv(out / "compare.csv", comp)
    e3.write_csv(out / "unseen40.csv", unseen)

    opt_samples = gs["opt120"][1]
    opt_rows = []
    for n in NS:
        ref = {o: {metric: per_image(o, "opt120", (0,), n, opt_samples, metric) for metric in opt_metrics} for o in ("V2", "CS")}
        for m in shown:
            row = {"n": n, "model": names[m]}
            for metric in opt_metrics:
                v = per_image(m, "heldout", (0,), n, opt_samples, metric)
                row[metric] = fs.mean_ok(v.values())
                for o in ("V2", "CS"):
                    d, _, p, _ = fs.compare(v, ref[o][metric])
                    row[f"{metric} - {o}"], row[f"p {metric} - {o}"] = d, p
            opt_rows.append(row)
        for o in ("V2", "CS"):
            opt_rows.append({"n": n, "model": "ControlSketch" if o == "CS" else o,
                             **{metric: fs.mean_ok(ref[o][metric].values()) for metric in opt_metrics}})
    e3.write_csv(out / "opt120.csv", opt_rows)

    # elements: the 10 (class, element) of the 3,000-image evaluation (4 px)
    prev = defaultdict(lambda: defaultdict(list))  # (model, n, class, element) -> sample -> recalls
    with (E3_OUT / "summary/element_recall_500.csv").open() as f:
        for r in csv.DictReader(f):
            prev[({"cond_iii": "iii500", "cond_ii": "ii500"}[r["method"]], int(r["n"]), r["class"], r["element"])][
                r["sample"]].append(float(r["recall"]))
    with (WP / "summary/element_recall.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] == A1:
                prev[("a1", int(r["n"]), r["class"], r["element"])][r["sample"]].append(float(r["recall"]))
    top = list(dict.fromkeys((r["class"], r["element"]) for r in csv.DictReader((E3_OUT / "summary/elements.csv").open())))
    items = sorted({(c, s) for (m, n, c, e), v in prev.items() if (c, e) in top for s in v})
    with ProcessPoolExecutor(8) as ex:
        new_rows = [r for rows in ex.map(e3.element_one, items, chunksize=4) for r in rows]
    e3.write_csv(out / "element_recall.csv", new_rows)
    for r in new_rows:
        prev[(r["method"], r["n"], r["class"], r["element"])][r["sample"]].append(r["recall"])
    el_rows = []
    for c, e in top:
        for n in NS:
            samples = sorted(prev[("iii500", n, c, e)])
            vals = {}
            for m in shown:
                if any(len(prev[(m, n, c, e)][s]) != len(SEEDS) for s in samples):
                    raise SystemExit(f"{m} {c} {e} n{n}: not {len(SEEDS)} seeds for every image")
                vals[m] = np.array([st.mean(prev[(m, n, c, e)][s]) for s in samples])
            row = {"class": c, "element": e, "n": n, "images": len(samples), **{names[m]: v.mean() for m, v in vals.items()}}
            for p in pairs:
                d = vals[p[0]] - vals[p[1]]
                row[pname[p]], row[f"p {pname[p]}"] = d.mean(), fs.wilcoxon_p(list(d))
            el_rows.append(row)
    e3.write_csv(out / "elements.csv", el_rows)

    figure(out, lists, names)

    def cell(r, p):
        return f"{r[pname[p]]:+.3f} ± {r[f'se {pname[p]}']:.3f} ({r[f'p {pname[p]}']:.2g})"

    head = ("| n | " + " | ".join(short[m] for m in shown) + " | "
            + " | ".join(f"{pname[p]} (p)" for p in PAIRS) + " |")
    sep = "|---|" + "---|" * (len(shown) + len(PAIRS))

    def line(label, r):
        return (f"| {label} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                + " | ".join(cell(r, p) for p in PAIRS) + " |")

    def nlabel(n):
        return "全体" if n == "all" else str(n)

    dice = {m: json.loads((base.RUNS / m / "dice.json").read_text()) for m in base.MODELS}
    contour = json.loads((base.RUNS / D1 / "diffusion/contour.json").read_text())
    md = ["# 輪郭の損失を拡散モデルの学習に加える（先生の案 11/18）", "",
          f"D1 = (iii) 500 の拡散モデルの学習に λ L_comp（λ = {dice[D1]['lambda']:.4f}）、D2 = λ L_dice（λ = {dice[D2]['lambda']:.4f}）を加えたもの。"
          f"予測 Ŝ⁰ を diffvg で {contour['size']} px・太さ {contour['width']:g} px に描き、ガウス（σ = {contour['sigma']:g} px）でぼかして "
          f"D = 1 − exp(−ぼかし / τ)（τ = {contour['tau']:.5f}、線の縁から {contour['reach']:g} px で D = {contour['level']:g}）。"
          "L_comp = 1 − Σ D·C / Σ C（C は構成要素の輪郭、評価の R_elem と同じ定義）、L_dice = 1 − 2 Σ D·T / (Σ D + Σ T)"
          "（T は外形＋C を同じ太さで描いて同じ方法でぼかしたもの）。λ は学習の初めの 10 バッチで λ·L_new が 0.2 L_raster の 0.3 倍になるように決めて固定。"
          "L_points は重みなし、そのほかは (iii) の α = 1 と同じ（公開モデルから 5K → 検証 → 10K、精製は LPIPS のみで公開の精製モデルから 10,000 ステップ）。"
          "α = 1 = (iii) 500＋重み付き L_points（final_wpoints）。"
          "取り分け 600 枚、太さ 5.0（w5）、乱数 3 つの平均。差は 1 枚ごと（乱数 3 つの平均）の差の平均 ± SE、p は Wilcoxon（画像ごとの対応あり）。"
          "全体は n 3 通りの 1 枚ごとの平均。(ii)・(iii) 500 は final_3000、α = 1 は final_wpoints の保存済みの値。"
          "構成要素の再現率（2 px）は同じ輪郭で許容距離を 2 px にしたもの（学習の 4 px とは別の測り方、ここで全条件を計算）。"
          "Recognition（ViT-H/14）は OpenCLIP ViT-H/14（参考）。", "",
          "## 0. まとめ（取り分け 600 枚、n 3 通りの平均）", "",
          "| 指標 | " + " | ".join(short[m] for m in shown) + " | " + " | ".join(f"{pname[p]} (p)" for p in PAIRS) + " |",
          "|---|" + "---|" * (len(shown) + len(PAIRS))]
    for metric in metrics:
        r = next(x for x in comp if x["n"] == "all" and x["metric"] == metric)
        md.append(f"| {mnames[metric]} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                  + " | ".join(cell(r, p) for p in PAIRS) + " |")
    md += ["", "## 1. Recognition", ""]
    for metric in ("Recognition", "Recognition_H14"):
        md += [f"### {mnames[metric]}", "", head, sep]
        for n in (*NS, "all"):
            md.append(line(nlabel(n), next(x for x in comp if x["n"] == n and x["metric"] == metric)))
        md.append("")
    md += ["## 2. そのほかの指標", ""]
    for metric in metrics[2:]:
        md += [f"### {mnames[metric]}", "", head, sep]
        for n in (*NS, "all"):
            md.append(line(nlabel(n), next(x for x in comp if x["n"] == n and x["metric"] == metric)))
        md.append("")
    md += ["## 3. 構成要素：200 枚で (iii) − (ii) が大きく負だった 10 組（final_3000 と同じ組、4 px）", "",
           "乱数 3 つの平均。差の列は（差、Wilcoxon の p）。", "",
           "| クラス | 要素 | n | 枚数 | " + " | ".join(short[m] for m in shown) + " | "
           + " | ".join(pname[p] for p in PAIRS) + " |",
           "|---|---|---|---|" + "---|" * (len(shown) + len(PAIRS))]
    for r in el_rows:
        md.append(f"| {r['class']} | {r['element']} | {r['n']} | {r['images']} | "
                  + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                  + " | ".join(f"{r[pname[p]]:+.3f}、{r[f'p {pname[p]}']:.2g}" for p in PAIRS) + " |")
    md += ["", "## 4. unseen40（乱数 3 つの平均、w5）", "", "| n | 指標 | " + " | ".join(short[m] for m in shown) + " | "
           + " | ".join(f"{pname[p]} (p)" for p in PAIRS) + " |",
           "|---|---|" + "---|" * (len(shown) + len(PAIRS))]
    for metric in metrics:
        for r in unseen:
            if r["metric"] == metric:
                md.append(f"| {nlabel(r['n'])} | {mnames[metric]} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown)
                          + " | " + " | ".join(cell(r, p) for p in PAIRS) + " |")
    md += ["", "## 5. 最適化との比較の 120 枚（乱数 0、w5）", "",
           "| n | 条件 | " + " | ".join(mnames[m] for m in opt_metrics if m in mnames) + " |",
           "|---|---|" + "---|" * len([m for m in opt_metrics if m in mnames])]
    for r in opt_rows:
        md.append(f"| {r['n']} | {r['model']} | " + " | ".join(f"{r[m]:.3f}" for m in opt_metrics if m in mnames) + " |")
    md += ["", "## 6. 生成例", "", "figure_examples.png：取り分けの各クラス 2 枚、n = 16、乱数 0、太さ 5.0。", "",
           "その他：compare.csv、unseen40.csv、main_table.csv、opt120.csv、elements.csv、element_recall.csv、r_elem2.csv。", ""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def figure(out, lists, names):
    """2 hold-out images per class (the first of the list), n 16, seed 0, w5: input and every condition"""
    import io

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    roots = {key: root / method for key, method, root in COMPARED}
    roots.update({m: OUT / "gen" / m for m in base.MODELS})  # the OUT of now
    order = [k for k, _, _ in COMPARED]
    picks = []
    for cls in sorted({c for c, _ in lists["heldout"]}):
        picks += [(c, f) for c, f in lists["heldout"] if c == cls][:2]
    fpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font, small = ImageFont.truetype(fpath, 18, index=0), ImageFont.truetype(fpath, 15, index=0)
    cell, pad, head = 220, 6, 34
    short = {D1: "D1", D2: "D2", "a1": "α = 1"}
    cols = ["入力"] + [short.get(k, names[k]) for k in order]
    img = Image.new("RGB", (pad + len(cols) * (cell + pad), head + len(picks) * (cell + pad + 22)), "white")
    dr = ImageDraw.Draw(img)
    for j, t in enumerate(cols):
        dr.text((pad + j * (cell + pad), 6), t, fill="black", font=font)
    for i, (c, f) in enumerate(picks):
        y = head + i * (cell + pad + 22)
        sample = Path(f).stem
        with np.load(base.ROOTS["heldout"] / c / f, allow_pickle=True) as z:
            inp = Image.open(io.BytesIO(z["image"].item())).convert("RGB")
        img.paste(inp.resize((cell, cell)), (pad, y))
        for j, k in enumerate(order):
            sk = Image.open(roots[k] / "heldout/s0" / c / sample / "n16_s0_w5.png").convert("RGB")
            img.paste(sk.resize((cell, cell), Image.LANCZOS), (pad + (j + 1) * (cell + pad), y))
        dr.text((pad, y + cell + 1), f"{c}/{sample}", fill="black", font=small)
    img.save(out / "figure_examples.png")


def main():
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    if cmd == "worker":
        return base.worker(e3.Ctx())
    if cmd == "sched":
        return sched()
    if cmd == "summary":
        return summary()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
