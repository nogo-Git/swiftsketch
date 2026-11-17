"""Final evaluation of (ii) / (iii) trained with 3,000 images (outputs/swiftsketch_runs_3000),
as tools/swiftsketch_final_eval.py: the hold-out 600 and unseen40, n = 16 / 24 / 32, seeds
0 / 1 / 2, guidance 2.5, batch 24, every sketch scored as generated and drawn again with
stroke-width 5.0 (w5). OUT = outputs/swiftsketch_eval/final_3000.

Not done again (saved values of outputs/swiftsketch_eval/final are used): the references,
the unseen40 features, the optimization (V2 / ControlSketch, the 120) and the latency (the
models have the same shape); prep writes the lists only (the same rows as final/lists).

    worker    (CUDA_VISIBLE_DEVICES = uuid) jobs gen.<cond>.<set>.<seed>
    sched     every 300 s a scan of the 48 GB GPUs of the passed list (as
              tools/swiftsketch_train_sched_3000.py: not npalgpu03, not the remake's GPUs
              while it runs, at most 10 with the remake, at most MAX_WORKERS 4); a GPU is free
              after two scans in a row; workers leave when someone else's process appears
              (the job continues on the next worker); when every job is done: summary
    summary   OUT/summary/: per_image.csv (the 2 models), main_table.csv (as the final
              summary's groups), compare_200_500.csv (hold-out 600, w5, the mean over the
              seeds per image, 500 - 200 per model and Wilcoxon p, with the saved values of
              final/summary/per_image.csv), opt120.csv (the 120, seed 0 and 3 seeds, against
              V2 / ControlSketch of the saved values), elements.csv (the 10 (class, element) in at
              least 10 images with the most negative (iii) - (ii) of element_recall/heldout.csv,
              mean over n: 200 and 500 per model), report.md

Usage: CUDA_VISIBLE_DEVICES=<uuid> python tools/swiftsketch_final_eval_3000.py worker
       setsid nohup python tools/swiftsketch_final_eval_3000.py sched >> OUT/sched.out 2>&1 < /dev/null &
       python tools/swiftsketch_final_eval_3000.py summary
"""

import csv
import json
import math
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
import gpu_owner  # noqa: E402
import swiftsketch_final_eval as base  # noqa: E402

base.other_users_on = gpu_owner.other_users_on  # the GPU check by UID (base.check_gpu)
base.RUNS = REPO / "outputs/swiftsketch_runs_3000"
base.MODELS = ("cond_iii", "cond_ii")
OLD = base.EV / "final"
OUT = base.EV / "final_3000"
SEEDS = (0, 1, 2)
NS = base.NS
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSim", "MS-SSIM", "R_out", "R_elem")
NAMES = {"cond_iii": "(iii)", "cond_ii": "(ii)"}
MIN_IMAGES = 10  # elements in fewer images left out of the 10 (elephant tail 3, cat claws 9)


class Ctx(base.Ctx):
    def __init__(self):
        super().__init__(False)
        self.out = OUT
        self.lists = OUT / "lists"

    def jobs(self):
        return (["prep"] + [f"gen.{m}.heldout.{s}" for s in self.seeds for m in base.MODELS]
                + [f"gen.{m}.unseen40.{s}" for s in self.seeds for m in base.MODELS])


def prep(ctx):
    base.make_lists(ctx)
    for name in ("heldout", "unseen40", "opt120"):
        if ctx.list(name).read_text() != (OLD / "lists" / f"{name}.txt").read_text():
            raise SystemExit(f"{name}: the list differs from {OLD / 'lists'}")
    for c, f in base.rows_of(ctx.list("unseen40")):
        if not (base.UNSEEN_DATA / c / f).exists():
            raise SystemExit(f"unseen40 features missing: {c}/{f}")


base.prep = prep


# ---------------------------------------------------------------- scheduler

def sched():
    import swiftsketch_train_sched_3000 as train

    ctx = Ctx()
    for d in ("marks", "claims", "workers", "failed"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    def event(msg):
        with (OUT / "sched.events").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")

    def gone(record):
        text = train.ssh(record["host"], f"ps -o cmd= -p {record['pid']}; true")
        return None if text is None else "swiftsketch_final_eval" not in text

    pool = [r for r in train.rows_of(train.POOL) if r[0] not in train.EXCLUDED_HOSTS]
    hosts = sorted({h for h, _ in pool})
    streak = {u: 0 for _, u in pool}
    launched = {}
    event(f"START pool {len(pool)} GPUs, max {train.base.MAX_WORKERS} workers")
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
            event("ALL_DONE; summary")
            with (OUT / "summary.log").open("a") as f:
                rc = subprocess.run([base.PY, "tools/swiftsketch_final_eval_3000.py", "summary"], cwd=REPO,
                                    stdout=f, stderr=f).returncode
            event(f"SUMMARY {'done' if rc == 0 else f'failed ({rc})'}; scheduler exits")
            return rc
        ready = left if "prep" in done else [j for j in left if j == "prep"]
        remake = train.remake_running()
        blocked = {u for p in train.REMAKE_POOLS for _, u in train.rows_of(p)} if remake else set()
        cap = min(train.base.MAX_WORKERS, train.TOTAL - train.remake_active()) if remake else train.base.MAX_WORKERS
        gpus = train.base.scan(hosts)
        rank = {u: next((r for k, r in train.base.RANK if k in gpus[u][1]), None) for _, u in pool if u in gpus}
        free_now = 0
        for _, u in pool:
            g = gpus.get(u)
            free = g is not None and g[3] == 0 and g[2] < 1024 and rank.get(u) is not None and u not in blocked
            free_now += free
            streak[u] = streak[u] + 1 if free else 0
        busy = set(workers) | set(launched)
        free = sorted((u for _, u in pool if streak[u] >= 2 and u not in busy), key=lambda u: rank[u])
        while free and len(busy) < min(cap, len(ready)):
            uuid = free.pop(0)
            host = gpus[uuid][0]
            train.ssh(host, f"cd {REPO}; CUDA_VISIBLE_DEVICES={uuid} setsid nohup {base.PY} tools/swiftsketch_final_eval_3000.py "
                            f"worker >> {OUT}/worker_{host}_{uuid[:12]}.log 2>&1 < /dev/null &", timeout=30)
            launched[uuid] = time.time()
            busy.add(uuid)
            streak[uuid] = 0
            event(f"WORKER_START {host} {uuid} {gpus[uuid][1]} (workers {len(busy)}/{cap}, jobs left {len(ready)})")
        with (OUT / "sched.log").open("a") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} workers={len(busy)} done={len(done)}/{len(ctx.jobs())} "
                    f"left={len(left)} failed={len(failed)} cap={cap} free_now={free_now}\n")
        time.sleep(train.base.INTERVAL)


# ---------------------------------------------------------------- summary

def score_one(job):
    import swiftsketch_final_summary as fs

    method, image_set, seed, n, width = job
    tag = f"n{n}_s{seed}" + ("_w5" if width == "w5" else "")
    gen = OUT / "gen" / method / image_set / f"s{seed}"
    scores = fs.score_dir_rows(gen, tag)
    want = [Path(f).stem for _, f in base.rows_of(OUT / "lists" / f"{image_set}.txt")]
    if sorted(scores) != sorted(want):
        raise SystemExit(f"{gen} {tag}: {len(scores)} of {len(want)} images scored")
    ref = fs.summarize_main_v2.Reference() if image_set == "unseen40" else fs.HeldoutReference()
    rows = []
    for sample, item in scores.items():
        item.update(method=method, set=image_set, seed=seed, n=n, width=width, sample=sample)
        fs.part_recall(item, ref)
        rows.append(item)
    return rows


def element_one(item):
    from scipy.ndimage import distance_transform_edt

    import swiftsketch_final_summary as fs
    from measure_edge_prf import INK_THRESHOLD, load_ink

    cls, sample = item
    _, contours = fs.HeldoutReference()(cls, sample)
    rows = []
    for m in base.MODELS:
        for s in SEEDS:
            for n in NS:
                path = OUT / f"gen/{m}/heldout/s{s}/{cls}/{sample}/n{n}_s{s}_w5.png"
                near = distance_transform_edt(~load_ink(path, INK_THRESHOLD, True)) <= fs.SIGMA
                for e, c in contours.items():
                    rows.append({"class": cls, "sample": sample, "element": e, "pixels": int(c.sum()), "method": m,
                                 "seed": s, "n": n, "recall": float((c & near).sum() / c.sum())})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary():
    import numpy as np

    import swiftsketch_final_summary as fs

    out = OUT / "summary"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, seed, n, w) for m in base.MODELS for s in ("heldout", "unseen40") for seed in SEEDS for n in NS
            for w in ("w5", "orig")]
    with ProcessPoolExecutor(8) as ex:
        records = [r for rows in ex.map(score_one, jobs) for r in rows]
    cols = ("method", "set", "seed", "n", "width", "class", "sample", *fs.METRICS, "sketch")
    write_csv(out / "per_image.csv", [{k: r[k] for k in cols} for r in records])
    new = {(r["method"], r["set"], r["seed"], r["n"], r["width"], r["sample"]): r for r in records}
    old = {}
    with (OLD / "summary/per_image.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] in ("cond_iii", "cond_ii", "V2", "CS") and r["width"] == "w5":
                old[(r["method"], r["set"], int(r["seed"]), int(r["n"]), r["width"], r["sample"])] = {
                    m: float(r[m]) for m in fs.METRICS}
    lists = {s: base.rows_of(OUT / "lists" / f"{s}.txt") for s in ("heldout", "unseen40", "opt120")}
    gs = fs.groups(lists)

    def per_image(index, m, image_set, seeds, n, samples, metric, width="w5"):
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
                        means = [fs.mean_ok([new[(m, image_set, seed, n, width, s)][metric] for s in samples]) for seed in SEEDS]
                        row[metric] = fs.fmt(st.mean(means), metric)
                        row[metric + "_sd"] = fs.fmt(st.stdev(means), metric)
                    main_rows.append(row)
    write_csv(out / "main_table.csv", main_rows)

    held = gs["heldout"][1]
    comp = []
    for n in NS:
        for m in base.MODELS:
            for metric in METRICS:
                a = per_image(new, m, "heldout", SEEDS, n, held, metric)
                b = per_image(old, m, "heldout", SEEDS, n, held, metric)
                d, se, p, k = fs.compare(a, b)
                comp.append({"n": n, "model": m, "metric": metric, "200": fs.mean_ok(b.values()),
                             "500": fs.mean_ok(a.values()), "diff_500_200": d, "se": se, "p": p, "images": k})
            if m == "cond_iii":
                for metric in METRICS:
                    for label, index in (("200", old), ("500", new)):
                        d, se, p, k = fs.compare(per_image(index, "cond_iii", "heldout", SEEDS, n, held, metric),
                                                 per_image(index, "cond_ii", "heldout", SEEDS, n, held, metric))
                        comp.append({"n": n, "model": f"(iii) - (ii) at {label}", "metric": metric, "200": "", "500": "",
                                     "diff_500_200": d, "se": se, "p": p, "images": k})
    write_csv(out / "compare_200_500.csv", comp)

    opt_samples = gs["opt120"][1]
    opt_rows = []
    for n in NS:
        ref = {o: {metric: per_image(old, o, "opt120", (0,), n, opt_samples, metric) for metric in METRICS} for o in ("V2", "CS")}
        for m in base.MODELS:
            for label, index in (("500", new), ("200", old)):
                for seeds in ((0,), SEEDS):
                    row = {"n": n, "model": m, "teachers": label, "seeds": len(seeds)}
                    for metric in METRICS:
                        v = per_image(index, m, "heldout", seeds, n, opt_samples, metric)
                        row[metric] = fs.mean_ok(v.values())
                        if seeds == (0,):
                            for o in ("V2", "CS"):
                                d, _, p, _ = fs.compare(v, ref[o][metric])
                                row[f"{metric} - {o}"], row[f"p {metric} - {o}"] = d, p
                    opt_rows.append(row)
        for o in ("V2", "CS"):
            opt_rows.append({"n": n, "model": o, "teachers": "", "seeds": 1,
                             **{metric: fs.mean_ok(ref[o][metric].values()) for metric in METRICS}})
    write_csv(out / "opt120.csv", opt_rows)

    # elements: the 10 (class, element) with the most negative (iii) - (ii) at 200
    prev = defaultdict(dict)
    with (base.EV / "element_recall/heldout.csv").open() as f:
        for r in csv.DictReader(f):
            prev[(r["class"], r["element"])][int(r["n"])] = r
    top = sorted((k for k in prev if int(prev[k][16]["images"]) >= MIN_IMAGES),
                 key=lambda k: st.mean(float(prev[k][n]["diff"]) for n in NS))[:10]
    old_rec = defaultdict(list)
    with (base.EV / "element_recall/recall.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] in base.MODELS and (r["class"], r["element"]) in top:
                old_rec[(r["method"], int(r["n"]), r["class"], r["element"], r["sample"])].append(float(r["recall"]))
    items = sorted({(c, s) for (_, _, c, e, s) in old_rec})
    with ProcessPoolExecutor(8) as ex:
        new_rows = [r for rows in ex.map(element_one, items, chunksize=4) for r in rows]
    new_rec = defaultdict(list)
    for r in new_rows:
        if (r["class"], r["element"]) in top:
            new_rec[(r["method"], r["n"], r["class"], r["element"], r["sample"])].append(r["recall"])
    write_csv(out / "element_recall_500.csv", new_rows)
    el_rows = []
    for c, e in top:
        samples = sorted({s for (m, n, cc, ee, s) in old_rec if (cc, ee) == (c, e)})
        for n in NS:
            row = {"class": c, "element": e, "n": n, "images": len(samples)}
            vals = {}
            for m in base.MODELS:
                for label, rec in (("200", old_rec), ("500", new_rec)):
                    vals[(m, label)] = np.array([st.mean(rec[(m, n, c, e, s)]) for s in samples])
                    row[f"{NAMES[m]} {label}"] = vals[(m, label)].mean()
                d = vals[(m, "500")] - vals[(m, "200")]
                row[f"{NAMES[m]} 500 - 200"], row[f"p {NAMES[m]}"] = d.mean(), fs.wilcoxon_p(list(d))
            for label in ("200", "500"):
                row[f"(iii) - (ii) {label}"] = (vals[("cond_iii", label)] - vals[("cond_ii", label)]).mean()
            el_rows.append(row)
    write_csv(out / "elements.csv", el_rows)

    names = {"F4": "F4", "P4": "P4", "R4": "R4", "Recognition": "Recognition", "DreamSim": "DreamSim",
             "MS-SSIM": "MS-SSIM", "R_out": "外形の再現率", "R_elem": "構成要素の再現率"}
    md = ["# 教師 200 枚と 500 枚（各クラス）の (ii)・(iii)", "",
          "取り分け 600 枚、太さ 5.0（w5）、乱数 3 つの平均。200 枚は outputs/swiftsketch_eval/final の保存済みの値、"
          "500 枚は final_3000。差は 1 枚ごと（乱数 3 つの平均）の 500 − 200 の平均 ± SE、p は Wilcoxon。"
          "DreamSim は小さいほど良い。", ""]
    for n in NS:
        md += [f"## n = {n}", "", "| 指標 | (ii) 200 | (ii) 500 | (ii) 500 − 200 (p) | (iii) 200 | (iii) 500 | (iii) 500 − 200 (p) | "
               "(iii) − (ii) 200 | (iii) − (ii) 500 (p) |", "|---|---|---|---|---|---|---|---|---|"]
        for metric in METRICS:
            r = {x["model"]: x for x in comp if x["n"] == n and x["metric"] == metric}
            cells = []
            for m in ("cond_ii", "cond_iii"):
                cells += [f"{r[m]['200']:.3f}", f"{r[m]['500']:.3f}", f"{r[m]['diff_500_200']:+.3f} ± {r[m]['se']:.3f} ({r[m]['p']:.2g})"]
            g2, g5 = r["(iii) - (ii) at 200"], r["(iii) - (ii) at 500"]
            md.append(f"| {names[metric]} | " + " | ".join(cells) + f" | {g2['diff_500_200']:+.3f} | {g5['diff_500_200']:+.3f} ({g5['p']:.2g}) |")
        md.append("")
    md += ["## 構成要素：200 枚で (iii) − (ii) が大きく負だった 10 組", "",
           "element_recall/heldout.csv で (iii) − (ii) の n 3 通りの平均の小さい順（要素のある画像が 10 枚未満の組は除く）。乱数 3 つの平均、p は 500 − 200 の Wilcoxon。", "",
           "| クラス | 要素 | n | 枚数 | (ii) 200 → 500 (p) | (iii) 200 → 500 (p) | (iii) − (ii) 200 → 500 |", "|---|---|---|---|---|---|---|"]
    for r in el_rows:
        md.append(f"| {r['class']} | {r['element']} | {r['n']} | {r['images']} | "
                  f"{r['(ii) 200']:.3f} → {r['(ii) 500']:.3f} ({r['p (ii)']:.2g}) | "
                  f"{r['(iii) 200']:.3f} → {r['(iii) 500']:.3f} ({r['p (iii)']:.2g}) | "
                  f"{r['(iii) - (ii) 200']:+.3f} → {r['(iii) - (ii) 500']:+.3f} |")
    md += ["", "## 最適化との比較の 120 枚（乱数 0、w5）", "",
           "| n | 条件 | 教師 | " + " | ".join(names[m] for m in METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for r in opt_rows:
        if r["seeds"] == 1:
            label = NAMES.get(r["model"], "ControlSketch" if r["model"] == "CS" else r["model"])
            md.append(f"| {r['n']} | {label} | {r['teachers']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    md += ["", "その他：main_table.csv（500 枚の 2 条件、最終評価と同じ群）、opt120.csv（V2・ControlSketch との差と p、乱数 3 つの平均）。", ""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    if cmd == "worker":
        return base.worker(Ctx())
    if cmd == "sched":
        return sched()
    if cmd == "summary":
        return summary()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
