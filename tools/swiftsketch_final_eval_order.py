"""Final evaluation of the run with the teacher's strokes in a fixed order of parts
(outputs/swiftsketch_runs_order, tools/swiftsketch_pipeline_order.py), the same as the evaluation
of the weighted L_points runs (tools/swiftsketch_final_eval_wpoints.py: the hold-out 600 and
unseen40, n = 16 / 24 / 32, seeds 0 / 1 / 2, guidance 2.5, batch 24, w5; the same lists).
OUT = outputs/swiftsketch_eval/final_order.

    worker    (CUDA_VISIBLE_DEVICES = uuid) jobs gen.<cond>.<set>.<seed>
    sched     as the weighted L_points evaluation (the 48 GB GPUs of the passed list, not npalgpu03,
              a GPU free after two scans in a row, workers leave when someone else comes), at most
              10 GPUs with my other jobs (tools/swiftsketch_train_sched_order.other_gpus) and at most
              4 workers; when every job is done: summary
    summary   OUT/summary/ as the weighted L_points evaluation, the columns (ii) 500, (iii) 500,
              alpha = 1 and the reordered run; alpha = 1 and the reordered run each minus (iii) 500
              with SE and Wilcoxon p (1. R_elem per n and over n, 2. the 10 (class, element),
              3. the other metrics, 4. unseen40, 5. opt120)
    The values of (iii) / (ii) 500 come from outputs/swiftsketch_eval/final_3000/summary, alpha = 1
    from outputs/swiftsketch_eval/final_wpoints/summary, V2 / ControlSketch (opt120) from
    outputs/swiftsketch_eval/final/summary.

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_final_eval_order.py worker
       setsid nohup python tools/swiftsketch_final_eval_order.py sched >> OUT/sched.out 2>&1 < /dev/null &
       python tools/swiftsketch_final_eval_order.py summary
"""

import csv
import json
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
import swiftsketch_train_sched_order as tw  # noqa: E402

base = e3.base
base.RUNS = REPO / "outputs/swiftsketch_runs_order"
base.MODELS = tuple(tw.CONDS)
OUT = base.EV / "final_order"
WP = base.EV / "final_wpoints"
A1 = "cond_iii_a1_d4_stroke0.5_norm"
e3.OUT = OUT  # e3.Ctx, e3.score_one and e3.element_one read it
E3_OUT = base.EV / "final_3000"
OLD = base.EV / "final"
SEEDS, NS, METRICS = e3.SEEDS, e3.NS, e3.METRICS
LABEL = {"cond_iii_order": "並べ替え"}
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
                rc = subprocess.run([base.PY, "tools/swiftsketch_final_eval_order.py", "summary"], cwd=REPO,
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
            t3.ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_final_eval_order.py "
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
    lists = {s: base.rows_of(OUT / "lists" / f"{s}.txt") for s in ("heldout", "unseen40", "opt120")}
    gs = fs.groups(lists)
    diffs = ("a1", *base.MODELS)  # each minus (iii) 500
    shown = ("ii500", "iii500", *diffs)
    names = {"ii500": "(ii) 500", "iii500": "(iii) 500", "a1": "α = 1", **LABEL}
    mnames = {"F4": "F4", "P4": "P4", "R4": "R4", "Recognition": "Recognition", "DreamSim": "DreamSim",
              "MS-SSIM": "MS-SSIM", "R_out": "外形の再現率", "R_elem": "構成要素の再現率"}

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

    comp, unseen = [], []
    for image_set, rows_out in (("heldout", comp), ("unseen40", unseen)):
        samples = gs[image_set][1]
        for n in NS:
            for metric in METRICS:
                vals = {m: per_image(m, image_set, SEEDS, n, samples, metric) for m in shown}
                row = {"set": image_set, "n": n, "metric": metric, "images": len(samples),
                       **{names[m]: fs.mean_ok(vals[m].values()) for m in shown}}
                for m in diffs:
                    d, se, p, _ = fs.compare(vals[m], vals["iii500"])
                    row[f"{names[m]} - (iii) 500"], row[f"se {names[m]}"], row[f"p {names[m]}"] = d, se, p
                rows_out.append(row)
    e3.write_csv(out / "unseen40.csv", unseen)

    opt_samples = gs["opt120"][1]
    opt_rows = []
    for n in NS:
        ref = {o: {metric: per_image(o, "opt120", (0,), n, opt_samples, metric) for metric in METRICS} for o in ("V2", "CS")}
        for m in ("iii500", *diffs):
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
    top = list(dict.fromkeys((r["class"], r["element"]) for r in csv.DictReader((E3_OUT / "summary/elements.csv").open())))
    items = sorted({(c, s) for (m, n, c, e), v in prev.items() if (c, e) in top for s in v})
    with ProcessPoolExecutor(8) as ex:
        new_rows = [r for rows in ex.map(e3.element_one, items, chunksize=4) for r in rows]
    e3.write_csv(out / "element_recall.csv", new_rows)
    new = defaultdict(lambda: defaultdict(list))
    for r in new_rows:
        new[(r["method"], r["n"], r["class"], r["element"])][r["sample"]].append(r["recall"])
    with (WP / "summary/element_recall.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] == A1:
                new[("a1", int(r["n"]), r["class"], r["element"])][r["sample"]].append(float(r["recall"]))
    el_rows = []
    for c, e in top:
        for n in NS:
            samples = sorted(prev[("iii500", n, c, e)])
            vals = {m: np.array([st.mean(src[(m, n, c, e)][s]) for s in samples])
                    for m, src in (("ii500", prev), ("iii500", prev), *((m, new) for m in diffs))}
            row = {"class": c, "element": e, "n": n, "images": len(samples), **{names[m]: v.mean() for m, v in vals.items()}}
            for m in diffs:
                d = vals[m] - vals["iii500"]
                row[f"{names[m]} - (iii) 500"], row[f"p {names[m]}"] = d.mean(), fs.wilcoxon_p(list(d))
            el_rows.append(row)
    e3.write_csv(out / "elements.csv", el_rows)

    def cell(r, m):
        return f"{r[f'{names[m]} - (iii) 500']:+.3f} ± {r[f'se {names[m]}']:.3f} ({r[f'p {names[m]}']:.2g})"

    # R_elem over n: the mean over n = 16 / 24 / 32 per image (seeds averaged)
    held = gs["heldout"][1]
    relem = {m: {s: st.mean(per_image(m, "heldout", SEEDS, n, [s], "R_elem")[s] for n in NS) for s in held} for m in shown}
    rall = {"set": "heldout", "n": "all", "metric": "R_elem", "images": len(held),
            **{names[m]: fs.mean_ok(relem[m].values()) for m in shown}}
    for m in diffs:
        d, se, p, _ = fs.compare(relem[m], relem["iii500"])
        rall[f"{names[m]} - (iii) 500"], rall[f"se {names[m]}"], rall[f"p {names[m]}"] = d, se, p
    comp.append(rall)
    e3.write_csv(out / "compare.csv", comp)

    head = ("| | " + " | ".join(names[m] for m in shown) + " | "
            + " | ".join(f"{names[m]} − (iii) 500 (p)" for m in diffs) + " |")
    sep = "|---|" + "---|" * (len(shown) + len(diffs))

    def line(label, r):
        return (f"| {label} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                + " | ".join(cell(r, m) for m in diffs) + " |")

    md = ["# 線の並び順をそろえた教師の (iii)（重みなし）", "",
          "取り分け 600 枚、太さ 5.0（w5）、乱数 3 つの平均。差は 1 枚ごと（乱数 3 つの平均）の「各条件 − (iii) 500（重みなし、並べ替えなし）」"
          "の平均 ± SE、p は Wilcoxon。(ii)・(iii) 500 は final_3000、α = 1（重み付き L_points、d = 4、線単位、割り直しあり）は final_wpoints の保存済みの値。"
          "DreamSim は小さいほど良い。", "",
          "## 1. 構成要素の再現率", "", head.replace("| |", "| n |", 1), sep]
    for n in NS:
        md.append(line(str(n), next(x for x in comp if x["n"] == n and x["metric"] == "R_elem")))
    md += [line("全体（n 3 通りの平均）", rall), ""]
    md += ["## 2. 構成要素：200 枚で (iii) − (ii) が大きく負だった 10 組（final_3000 と同じ組）", "",
           "乱数 3 つの平均、p は「各条件 − (iii) 500」の Wilcoxon。", "",
           "| クラス | 要素 | n | 枚数 | (ii) 500 | (iii) 500 | "
           + " | ".join(f"{names[m]}（− (iii) 500、p）" for m in diffs) + " |",
           "|---|---|---|---|---|---|" + "---|" * len(diffs)]
    for r in el_rows:
        md.append(f"| {r['class']} | {r['element']} | {r['n']} | {r['images']} | {r['(ii) 500']:.3f} | {r['(iii) 500']:.3f} | "
                  + " | ".join(f"{r[names[m]]:.3f}（{r[f'{names[m]} - (iii) 500']:+.3f}、{r[f'p {names[m]}']:.2g}）"
                               for m in diffs) + " |")
    md += ["", "## 3. そのほかの指標", ""]
    for n in NS:
        md += [f"### n = {n}", "", head.replace("| |", "| 指標 |", 1), sep]
        for metric in ("F4", "R_out", "Recognition", "DreamSim", "MS-SSIM", "P4", "R4"):
            md.append(line(mnames[metric], next(x for x in comp if x["n"] == n and x["metric"] == metric)))
        md.append("")
    md += ["## 4. unseen40（乱数 3 つの平均、w5）", "", "| n | 指標 | " + " | ".join(names[m] for m in shown) + " | "
           + " | ".join(f"{names[m]} − (iii) 500 (p)" for m in diffs) + " |",
           "|---|---|" + "---|" * (len(shown) + len(diffs))]
    for r in unseen:
        md.append(f"| {r['n']} | {mnames[r['metric']]} | " + " | ".join(f"{r[names[m]]:.3f}" for m in shown) + " | "
                  + " | ".join(cell(r, m) for m in diffs) + " |")
    md += ["", "## 5. 最適化との比較の 120 枚（乱数 0、w5）", "",
           "| n | 条件 | " + " | ".join(mnames[m] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for r in opt_rows:
        md.append(f"| {r['n']} | {r['model']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    md += ["", "その他：main_table.csv（並べ替え、最終評価と同じ群）、opt120.csv（V2・ControlSketch との差と p）、"
           "element_recall.csv。", ""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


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
