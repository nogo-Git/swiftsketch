"""Final evaluation of the runs with a CLIP term in the refinement training (outputs/swiftsketch_runs_clip,
tools/swiftsketch_pipeline_clip.py), the same as the earlier evaluations (tools/swiftsketch_final_eval_3000.py:
the hold-out 600 and unseen40, n = 16 / 24 / 32, seeds 0 / 1 / 2, guidance 2.5, batch 24, w5; the same
lists). OUT = outputs/swiftsketch_eval/final_clip.

    worker    (CUDA_VISIBLE_DEVICES = uuid) jobs gen.<cond>.<set>.<seed>; when every gen job is done,
              the job vith: Recognition with OpenCLIP ViT-H/14 (tools/recognition_openclip.py, used neither
              by the evaluation nor by the training) of the w5 sketches of every compared condition
              (heldout and unseen40, seeds 0-2, n 16 / 24 / 32) -> OUT/vith/recognition_h14.csv
    sched     as the earlier evaluations (the 48 GB GPUs of the passed list, not npalgpu03, a GPU free after
              two scans in a row, workers leave when someone else comes), at most 10 GPUs with my other
              jobs (tools/swiftsketch_train_sched_clip.other_gpus), at most 4 workers; then summary
    summary   OUT/summary/: report.md (1. Recognition (ViT-L/14, the evaluation's) and Recognition (ViT-H/14,
              reference) per n and over n, 2. F4, R_out, R_elem, DreamSim, MS-SSIM, P4, R4, 3. the 10 (class,
              element), 4. unseen40, 5. opt120), the columns (ii) 500, (iii) 500, alpha = 1, reordered, CLIP
              text, CLIP image; each minus (iii) 500 with SE and Wilcoxon p; figure_examples.png (2 hold-out
              images per class, n 16, seed 0: input and every condition)
    The values of (iii) / (ii) 500 come from outputs/swiftsketch_eval/final_3000, alpha = 1 from final_wpoints,
    the reordered run from final_order, V2 / ControlSketch (opt120) from final.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_final_eval_clip.py worker
       setsid nohup python tools/swiftsketch_final_eval_clip.py sched >> OUT/sched.out 2>&1 < /dev/null &
       python tools/swiftsketch_final_eval_clip.py summary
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
import swiftsketch_train_sched_clip as tw  # noqa: E402

base = e3.base
base.RUNS = REPO / "outputs/swiftsketch_runs_clip"
base.MODELS = tuple(tw.CONDS)
OUT = base.EV / "final_clip"
ORD = base.EV / "final_order"
ORDER = "cond_iii_order"
WP = base.EV / "final_wpoints"
A1 = "cond_iii_a1_d4_stroke0.5_norm"
e3.OUT = OUT  # e3.Ctx, e3.score_one and e3.element_one read it
E3_OUT = base.EV / "final_3000"
OLD = base.EV / "final"
SEEDS, NS, METRICS = e3.SEEDS, e3.NS, e3.METRICS
LABEL = {"cond_iii_refine_cliptext": "CLIP text", "cond_iii_refine_clipimage": "CLIP image"}
MAX_WORKERS = 4
_DO = base.do


def _do(ctx, job):
    """base.do splits the job on "."; the condition names have "0.5" in them (stroke0.5), so a
    gen job is read from the right: gen.<model>.<image set>.<seed>"""
    if job.startswith("gen."):
        model, image_set, seed = job[len("gen."):].rsplit(".", 2)
        return base.gen(ctx, model, image_set, int(seed))
    return _DO(ctx, job)


base.do = _do  # base.work calls do() through the module

# the gen outputs of every compared condition: (label key, method, gen root)
COMPARED = (("ii500", "cond_ii", E3_OUT / "gen"), ("iii500", "cond_iii", E3_OUT / "gen"), ("a1", A1, WP / "gen"),
            ("order", ORDER, ORD / "gen")) + tuple((m, m, OUT / "gen") for m in base.MODELS)
_JOBS = e3.Ctx.jobs


def _jobs(self):
    """the gen jobs, then vith once every gen job is done"""
    jobs = _JOBS(self)
    gens = [j for j in jobs if j.startswith("gen.")]
    if all((OUT / "marks" / f"{j}.done").exists() for j in gens):
        jobs = jobs + ["vith"]
    return jobs


e3.Ctx.jobs = _jobs


def vith(ctx):
    import recognition_openclip as ro

    rows = []
    for key, method, root in COMPARED:
        for image_set in ("heldout", "unseen40"):
            for c, f in base.rows_of(ctx.list(image_set)):
                sample = Path(f).stem
                for seed in SEEDS:
                    for n in NS:
                        path = root / method / image_set / f"s{seed}" / c / sample / f"n{n}_s{seed}_w5.png"
                        if not path.exists():
                            raise SystemExit(f"{path} missing")
                        rows.append({"key": key, "method": method, "set": image_set, "seed": seed, "n": n, "class": c,
                                     "sample": sample, "sketch_image": str(path)})
    others = base.other_users_on(os.environ["CUDA_VISIBLE_DEVICES"]) if hasattr(base, "other_users_on") else []
    if others:
        base.log(f"YIELD other users on the GPU: {others}")
        sys.exit(base.YIELD)
    scorer = ro.Scorer()
    scores = []
    for s in range(0, len(rows), 2048):  # the GPU checked between chunks
        scores += scorer.score([(r["sketch_image"], r["class"]) for r in rows[s:s + 2048]])
        others = base.other_users_on(os.environ["CUDA_VISIBLE_DEVICES"]) if hasattr(base, "other_users_on") else []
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
    pool = [r for r in t3.rows_of(t3.POOL) if r[0] not in t3.EXCLUDED_HOSTS]
    hosts = sorted({h for h, _ in pool})
    streak = {u: 0 for _, u in pool}
    launched = {}
    event(f"START {list(base.MODELS)} pool {len(pool)} GPUs, max {MAX_WORKERS} workers, {tw.TOTAL} with my other jobs")
    while True:
        if (OUT / "STOP").exists():
            event("STOP file; scheduler exits")
            return 0
        workers = {}
        for path in (OUT / "workers").glob("*.json"):
            record = json.loads(path.read_text())
            if gone(record):
                path.unlink(missing_ok=True)
                event(f"WORKER_GONE {record['host']} {record['gpu']}")
            else:
                workers[record["gpu"]] = record
        for claim in (OUT / "claims").iterdir():
            who = claim / "who.json"
            if who.exists() and gone(json.loads(who.read_text())):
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
            if not (E3_OUT / "summary/report.md").exists():  # the values of (iii) / (ii) 500
                with (OUT / "sched.log").open("a") as f:
                    f.write(f"{time.strftime('%m-%d %H:%M:%S')} generation done; waiting for {E3_OUT}/summary\n")
                time.sleep(base_interval())
                continue
            event("ALL_DONE; summary")
            with (OUT / "summary.log").open("a") as f:
                rc = subprocess.run([base.PY, "tools/swiftsketch_final_eval_clip.py", "summary"], cwd=REPO,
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
            t3.ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_final_eval_clip.py "
                         f"worker >> {OUT}/worker_{host}_{uuid[:12]}.log 2>&1 < /dev/null &", timeout=30)
            launched[uuid] = time.time()
            busy.add(uuid)
            streak[uuid] = 0
            event(f"WORKER_START {host} {uuid} {gpus[uuid][1]} (workers {len(busy)}/{cap}, my other GPUs {others}, "
                  f"jobs left {len(ready)})")
        with (OUT / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} workers={len(busy)} done={len(done)}/{len(ctx.jobs())} "
                    f"left={len(left)} failed={len(failed)} others={others} cap={cap} free_now={free_now}\n")
        time.sleep(base_interval())


def base_interval():
    return tw.base.INTERVAL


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
    index.update(read_index(E3_OUT / "summary/per_image.csv", ("cond_iii", "cond_ii"),
                            {"cond_iii": "iii500", "cond_ii": "ii500"}))
    index.update(read_index(OLD / "summary/per_image.csv", ("V2", "CS")))
    index.update(read_index(WP / "summary/per_image.csv", (A1,), {A1: "a1"}))
    index.update(read_index(ORD / "summary/per_image.csv", (ORDER,), {ORDER: "order"}))
    h14 = {}
    for r in csv.DictReader((OUT / "vith/recognition_h14.csv").open()):
        h14[(r["key"], r["set"], int(r["seed"]), int(r["n"]), "w5", r["sample"])] = float(r["recognition_h14"])
    for k, v in h14.items():
        if k in index:
            index[k]["Recognition_H14"] = v
        elif k[0] in ("ii500", "iii500", "a1", "order", *base.MODELS):
            raise SystemExit(f"ViT-H/14 score without the other metrics: {k}")
    lists = {s: base.rows_of(OUT / "lists" / f"{s}.txt") for s in ("heldout", "unseen40", "opt120")}
    gs = fs.groups(lists)
    diffs = ("a1", "order", *base.MODELS)  # each minus (iii) 500
    shown = ("ii500", "iii500", *diffs)
    names = {"ii500": "(ii) 500", "iii500": "(iii) 500", "a1": "α = 1", "order": "並べ替え", **LABEL}
    mnames = {"F4": "F4", "P4": "P4", "R4": "R4", "Recognition": "Recognition（ViT-L/14、評価）",
              "Recognition_H14": "Recognition（ViT-H/14、参考）", "DreamSim": "DreamSim", "MS-SSIM": "MS-SSIM",
              "R_out": "外形の再現率", "R_elem": "構成要素の再現率"}
    metrics = ("Recognition", "Recognition_H14", "F4", "R_out", "R_elem", "DreamSim", "MS-SSIM", "P4", "R4")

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
        for m in diffs:
            d, se, p, _ = fs.compare(vals[m], vals["iii500"])
            row[f"{names[m]} - (iii) 500"], row[f"se {names[m]}"], row[f"p {names[m]}"] = d, se, p
        return row

    comp, unseen = [], []
    for image_set, rows_out in (("heldout", comp), ("unseen40", unseen)):
        samples = gs[image_set][1]
        for metric in metrics:
            for n in NS:
                rows_out.append(compare_row(image_set, n, metric,
                                            {m: per_image(m, image_set, SEEDS, n, samples, metric) for m in shown}))
            # over n: the mean over n = 16 / 24 / 32 per image (seeds averaged)
            rows_out.append(compare_row(image_set, "all", metric, {m: {s: st.mean(
                per_image(m, image_set, SEEDS, n, [s], metric)[s] for n in NS) for s in samples} for m in shown}))
    e3.write_csv(out / "compare.csv", comp)
    e3.write_csv(out / "unseen40.csv", unseen)

    opt_samples = gs["opt120"][1]
    opt_rows = []
    for n in NS:
        ref = {o: {metric: per_image(o, "opt120", (0,), n, opt_samples, metric) for metric in METRICS} for o in ("V2", "CS")}
        for m in shown:
            row = {"n": n, "model": names[m]}
            for metric in METRICS:
                v = per_image(m, "heldout", (0,), n, opt_samples, metric)
                row[metric] = fs.mean_ok(v.values())
                for o in ("V2", "CS"):
                    d, _, p, _ = fs.compare(v, ref[o][metric])
                    row[f"{metric} - {o}"], row[f"p {metric} - {o}"] = d, p
            opt_rows.append(row)
        for o in ("V2", "CS"):
            opt_rows.append({"n": n, "model": "ControlSketch" if o == "CS" else o,
                             **{metric: fs.mean_ok(ref[o][metric].values()) for metric in METRICS}})
    e3.write_csv(out / "opt120.csv", opt_rows)

    # elements: the 10 (class, element) of the 3,000-image evaluation
    prev = defaultdict(lambda: defaultdict(list))  # (model, n, class, element) -> sample -> recalls
    with (E3_OUT / "summary/element_recall_500.csv").open() as f:
        for r in csv.DictReader(f):
            prev[({"cond_iii": "iii500", "cond_ii": "ii500"}[r["method"]], int(r["n"]), r["class"], r["element"])][
                r["sample"]].append(float(r["recall"]))
    for path, method, key in ((WP / "summary/element_recall.csv", A1, "a1"),
                              (ORD / "summary/element_recall.csv", ORDER, "order")):
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["method"] == method:
                    prev[(key, int(r["n"]), r["class"], r["element"])][r["sample"]].append(float(r["recall"]))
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
            vals = {m: np.array([st.mean(prev[(m, n, c, e)][s]) for s in samples]) for m in shown}
            row = {"class": c, "element": e, "n": n, "images": len(samples), **{names[m]: v.mean() for m, v in vals.items()}}
            for m in diffs:
                d = vals[m] - vals["iii500"]
                row[f"{names[m]} - (iii) 500"], row[f"p {names[m]}"] = d.mean(), fs.wilcoxon_p(list(d))
            el_rows.append(row)
    e3.write_csv(out / "elements.csv", el_rows)

    figure(out, lists, names)

    def cell(r, m):
        return f"{r[f'{names[m]} - (iii) 500']:+.3f} ± {r[f'se {names[m]}']:.3f} ({r[f'p {names[m]}']:.2g})"

    head = ("| | " + " | ".join(names[m] for m in shown) + " | "
            + " | ".join(f"{names[m]} − (iii) 500 (p)" for m in diffs) + " |")
    sep = "|---|" + "---|" * (len(shown) + len(diffs))

    def line(label, r):
        return (f"| {label} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                + " | ".join(cell(r, m) for m in diffs) + " |")

    def nlabel(n):
        return "全体（n 3 通りの平均）" if n == "all" else str(n)

    lam = {LABEL[m]: json.loads((base.RUNS / m / "clip_run.json").read_text())["lambda"] for m in base.MODELS}
    md = ["# 精製ネットワークの学習に CLIP の項を加えた (iii) 500", "",
          "拡散モデルは (iii) 500 のまま、精製の学習に λ_clip · (1 − cos(CLIP ViT-B/32(拡張(描画)), e)) を加えた"
          f"（{'、'.join(f'{k} λ_clip = {v:.4g}' for k, v in lam.items())}）。"
          "取り分け 600 枚、太さ 5.0（w5）、乱数 3 つの平均。差は 1 枚ごと（乱数 3 つの平均）の「各条件 − (iii) 500」の平均 ± SE、"
          "p は Wilcoxon。(ii)・(iii) 500 は final_3000、α = 1 は final_wpoints、並べ替えは final_order の保存済みの値。"
          "Recognition（ViT-H/14）は OpenCLIP ViT-H/14（laion2b_s32b_b79k）で評価と同じ分類（学習にも評価にも使っていない CLIP、参考）。"
          "DreamSim は小さいほど良い。", "", "## 1. Recognition", ""]
    for metric in ("Recognition", "Recognition_H14"):
        md += [f"### {mnames[metric]}", "", head.replace("| |", "| n |", 1), sep]
        for n in (*NS, "all"):
            md.append(line(nlabel(n), next(x for x in comp if x["n"] == n and x["metric"] == metric)))
        md.append("")
    md += ["## 2. そのほかの指標", ""]
    for metric in ("F4", "R_out", "R_elem", "DreamSim", "MS-SSIM", "P4", "R4"):
        md += [f"### {mnames[metric]}", "", head.replace("| |", "| n |", 1), sep]
        for n in (*NS, "all"):
            md.append(line(nlabel(n), next(x for x in comp if x["n"] == n and x["metric"] == metric)))
        md.append("")
    md += ["## 3. 構成要素：200 枚で (iii) − (ii) が大きく負だった 10 組（final_3000 と同じ組）", "",
           "乱数 3 つの平均、各条件の値（− (iii) 500、Wilcoxon の p）。", "",
           "| クラス | 要素 | n | 枚数 | (ii) 500 | (iii) 500 | " + " | ".join(names[m] for m in diffs) + " |",
           "|---|---|---|---|---|---|" + "---|" * len(diffs)]
    for r in el_rows:
        md.append(f"| {r['class']} | {r['element']} | {r['n']} | {r['images']} | {r['(ii) 500']:.3f} | {r['(iii) 500']:.3f} | "
                  + " | ".join(f"{r[names[m]]:.3f}（{r[f'{names[m]} - (iii) 500']:+.3f}、{r[f'p {names[m]}']:.2g}）"
                               for m in diffs) + " |")
    md += ["", "## 4. unseen40（乱数 3 つの平均、w5）", "", "| n | 指標 | " + " | ".join(names[m] for m in shown) + " | "
           + " | ".join(f"{names[m]} − (iii) 500 (p)" for m in diffs) + " |",
           "|---|---|" + "---|" * (len(shown) + len(diffs))]
    for metric in metrics:
        for r in unseen:
            if r["metric"] == metric:
                md.append(f"| {r['n']} | {mnames[metric]} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                          + " | ".join(cell(r, m) for m in diffs) + " |")
    md += ["", "## 5. 最適化との比較の 120 枚（乱数 0、w5）", "",
           "| n | 条件 | " + " | ".join(mnames[m] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for r in opt_rows:
        md.append(f"| {r['n']} | {r['model']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    md += ["", "## 6. 生成例", "", "figure_examples.png：取り分けの各クラス 2 枚、n = 16、乱数 0、太さ 5.0。", "",
           "その他：compare.csv、unseen40.csv、main_table.csv（CLIP の 2 条件、最終評価と同じ群）、opt120.csv、"
           "elements.csv、element_recall.csv。", ""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def figure(out, lists, names):
    """2 hold-out images per class (the first of the list), n 16, seed 0, w5: input and every condition"""
    import io

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    roots = {key: root / method for key, method, root in COMPARED}
    order = ("ii500", "iii500", "a1", "order", *base.MODELS)
    picks = []
    for cls in sorted({c for c, _ in lists["heldout"]}):
        picks += [(c, f) for c, f in lists["heldout"] if c == cls][:2]
    fpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font, small = ImageFont.truetype(fpath, 20, index=0), ImageFont.truetype(fpath, 15, index=0)
    cell, pad, head = 220, 6, 34
    cols = ["入力"] + [names[k] for k in order]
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
