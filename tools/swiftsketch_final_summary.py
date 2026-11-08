"""Tables of the final evaluation (tools/swiftsketch_final_eval.py; CPU).

Metrics per sketch: F4 / P4 / R4 / skel_px (tools/measure_edge_prf.py, sigma 4),
Recognition, DreamSim, MS-SSIM, and the part recall of tools/summarize_main_v2.py:
    R_out    share of the object outline (boundary of the npz mask) within 4 px of the
             thinned sketch
    R_elem   unweighted mean over the elements of the same share for each element
             contour (SAM 3 mask boundary minus the pixels within 4 px of the outline,
             elements with fewer than 30 contour pixels left out)
    hold-out: the elements and masks of the V2 table (outputs/opt_compare/sam3 and
    runs/_semantic_cache), mapped to the original frame with the reframing that
    object_sketching.get_target applies (computed again from the mask; checked against
    the config.npy of the V2 runs of the 120); unseen40: the main table's references
    (summarize_main_v2.Reference)

Tables (w5 = drawn again with stroke-width 5.0 at 512, the main one; orig = as generated):
    main       per (model, image group, n, width): the mean over the seeds of the image
               means, and the sample SD (ddof 1) of the seed means
    groups     heldout (600), heldout without the bottom-edge images (bottom share of the
               mask >= 0.5, outputs/teacher_v2/bottom_share.csv), heldout seen / unseen by
               the public model (cat, dog, fish / bird, lion, elephant), unseen40 (40),
               unseen40 seen / unseen (bicycle, horse, rabbit / the other 5)
    compare    per image the mean over the seeds of A - B, then mean, SE and the two-sided
               Wilcoxon signed-rank p, for the pairs of PAIRS
    opt120     the 120 images: the 5 models (seed 0, and the mean of 3 seeds), V2 and
               ControlSketch (seed 0), w5; A - B for every model against V2 and against CS
    timing     SwiftSketch: seconds per image in batches of 24 (generation.json, by GPU),
               and batch 1 on an RTX 6000 Ada (median); V2 and ControlSketch on the Ada:
               the 2,000 iterations (svg_to_png/iter_0000.png -> iter_2000.png) and the run

Writes OUT/summary/{per_image.csv, main_table.csv, comparisons.csv, opt120.csv,
opt120_comparisons.csv, timing.csv, summary.md}.

Usage: python tools/swiftsketch_final_summary.py [--trial]
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_e3_table1_rounding import half_up  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402
import summarize_main_v2  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EV = REPO / "outputs/swiftsketch_eval"
OPT = REPO / "outputs/opt_compare"
DATA = REPO / "outputs/swiftsketch_data"
BOTTOM = REPO / "outputs/teacher_v2/bottom_share.csv"
MODELS = ("cond_iii", "cond_ii", "cond_i", "cond_ref", "public")
NS = (16, 24, 32)
SIGMA = 4.0
MIN_PX = 30
TOUCH = 0.5
RENDER, RATIO = 512, 0.75  # ControlSketch's render_size and object_size_ratio
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSim", "MS-SSIM", "skel_px", "R_out", "R_elem")
SEEN = {"cat", "dog", "fish", "bicycle", "horse", "rabbit"}
PAIRS = (("cond_iii", "cond_ii"), ("cond_ii", "cond_i"), ("cond_ii", "cond_ref"), ("cond_iii", "cond_ref"),
         ("cond_iii", "public"), ("cond_ii", "public"), ("cond_i", "public"), ("cond_ref", "public"))
NAMES = {"cond_iii": "(iii)", "cond_ii": "(ii)", "cond_i": "(i)", "cond_ref": "参考", "public": "公開",
         "V2": "V2", "CS": "ControlSketch"}


def rows_of(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


def csv_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def digits(metric):
    return 1 if metric == "skel_px" else 3


def fmt(value, metric):
    return "nan" if value != value else half_up(value, digits(metric))


def reframe(mask):
    """object_sketching.get_target's reframing of an npz mask: config-like dict (empty: none)"""
    test = (mask >= 0.5).astype(np.float32)
    ys, xs = np.where(test != 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    target = int(RENDER * RATIO)
    if max(w, h) <= target:
        return {}
    if w > h:
        nw, nh = target, int((target / w) * h)
    else:
        nw, nh = int((target / h) * w), target
    size = mask.shape
    return {"original_center_y": (y0 + (y1 - y0) / 2) / size[0], "original_center_x": (x0 + (x1 - x0) / 2) / size[1],
            "scale_w": nw / w, "scale_h": nh / h}


class HeldoutReference:
    """outline and element contours of a hold-out image (cached)"""

    def __init__(self):
        self.cache = {}

    def __call__(self, cls, sample):
        if sample not in self.cache:
            with np.load(DATA / "heldout" / cls / f"{sample}.npz", allow_pickle=True) as d:
                mask = np.asarray(d["mask"], dtype=np.float32)
            fg = mask > 0
            outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
            near_outline = distance_transform_edt(~outline) <= SIGMA
            info = json.loads((OPT / "sam3" / cls / f"{sample}.json").read_text())
            masks = np.load(OPT / "runs/_semantic_cache" / info["cache_hash"] / f"masks_{info['segmentation_key']}.npz")
            names = list(masks["names"])
            config = reframe(mask)
            contours = {}
            for name in info["n_strokes_n16"]:
                if name not in names:
                    continue
                m = to_original(masks[f"mask_{names.index(name):04d}"], config)
                edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
                contour = edge & ~near_outline
                if contour.sum() >= MIN_PX:
                    contours[name] = contour
            self.cache[sample] = (outline, contours)
        return self.cache[sample]


def check_reframe(samples):
    """the reframing computed from the mask against config.npy of the V2 runs; [problems]"""
    problems = []
    for cls, sample in samples:
        runs = glob.glob(str(OPT / f"runs/T16_s0/{cls}/{sample}/*/config.npy"))
        if not runs:
            continue
        config = np.load(runs[0], allow_pickle=True).item()
        with np.load(DATA / "heldout" / cls / f"{sample}.npz", allow_pickle=True) as d:
            mine = reframe(np.asarray(d["mask"], dtype=np.float32))
        for k in ("original_center_x", "original_center_y", "scale_w", "scale_h"):
            theirs = config.get(k)
            if (theirs is None) != (k not in mine) or (theirs is not None and abs(theirs - mine[k]) > 1e-9):
                problems.append(f"{cls}/{sample} {k}: config {theirs}, computed {mine.get(k)}")
        meta = json.loads(Path(runs[0]).with_name("meta.json").read_text())
        names = [p["name"] for p in meta["effective_parts"] if p["name"] != "outline"]
        listed = list(json.loads((OPT / "sam3" / cls / f"{sample}.json").read_text())["n_strokes_n16"])
        if names != listed:
            problems.append(f"{cls}/{sample} elements: run {names}, sam3 {listed}")
    return problems


def score_dir_rows(gen, tag):
    """{sample: metrics} from GEN/scores of tools/swiftsketch_eval.py"""
    s = gen / "scores"
    out = {}
    for r in csv_rows(s / f"{tag}_edge_prf.csv"):
        if float(r["sigma"]) == SIGMA:
            out[r["sample_id"]] = {"class": r["class_name"], "F4": float(r["f_score"]), "P4": float(r["precision"]),
                                   "R4": float(r["recall"]), "skel_px": int(r["n_sketch_px"])}
    for r in csv_rows(s / f"{tag}_scores.csv"):
        out[r["sample_id"]].update(Recognition=float(r["recognition_score"]), sketch=r["sketch_image"])
    for r in json.loads((s / f"{tag}_perceptual.json").read_text())["results"]:
        item = out[r["sample_id"]]
        if r["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{gen} {tag} {r['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSim=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
    return out


def part_recall(item, reference):
    outline, contours = reference(item["class"], item["sample"])
    ink = load_ink(Path(item["sketch"]), INK_THRESHOLD, True)
    if ink.shape != outline.shape:
        raise SystemExit(f"{item['sketch']}: {ink.shape} vs mask {outline.shape}")
    near = distance_transform_edt(~ink) <= SIGMA
    item["R_out"] = float((outline & near).sum() / outline.sum())
    item["R_elem"] = (st.mean(float((c & near).sum() / c.sum()) for c in contours.values()) if contours
                      else float("nan"))


def collect(out, seeds):
    refs = {"heldout": HeldoutReference(), "unseen40": summarize_main_v2.Reference()}
    lists = {s: rows_of(out / "lists" / f"{s}.txt") for s in ("heldout", "unseen40", "opt120")}
    records = []
    jobs = [(m, s, seed, n, w) for m in MODELS for s in ("heldout", "unseen40") for seed in seeds for n in NS
            for w in ("w5", "orig")]
    jobs += [(m, "opt120", 0, n, "w5") for m in ("V2", "CS") for n in NS]
    for method, image_set, seed, n, width in jobs:
        tag = f"n{n}_s{seed}" + ("_w5" if width == "w5" else "")
        gen = out / "opt" / method if image_set == "opt120" else out / "gen" / method / image_set / f"s{seed}"
        scores = score_dir_rows(gen, tag)
        want = [Path(f).stem for _, f in lists[image_set]]
        if sorted(scores) != sorted(want) or any(m not in v for v in scores.values()
                                                 for m in ("F4", "Recognition", "DreamSim")):
            raise SystemExit(f"{gen} {tag}: {len(scores)} of {len(want)} images scored")
        for sample, item in scores.items():
            item.update(method=method, set=image_set, seed=seed, n=n, width=width, sample=sample)
            part_recall(item, refs["unseen40" if image_set == "unseen40" else "heldout"])
            records.append(item)
        print(f"{method} {image_set} s{seed} n{n} {width}: {len(scores)}", flush=True)
    return records, lists


def groups(lists):
    bottom = {(r["class"], Path(r["file"]).stem) for r in csv_rows(BOTTOM) if float(r["bottom_share"]) >= TOUCH}
    held = [(c, Path(f).stem) for c, f in lists["heldout"]]
    unseen = [(c, Path(f).stem) for c, f in lists["unseen40"]]
    return {
        "heldout": ("heldout", {s for _, s in held}),
        "heldout_no_bottom": ("heldout", {s for c, s in held if (c, s) not in bottom}),
        "heldout_seen": ("heldout", {s for c, s in held if c in SEEN}),
        "heldout_unseen": ("heldout", {s for c, s in held if c not in SEEN}),
        "unseen40": ("unseen40", {s for _, s in unseen}),
        "unseen40_seen": ("unseen40", {s for c, s in unseen if c in SEEN}),
        "unseen40_unseen": ("unseen40", {s for c, s in unseen if c not in SEEN}),
        "opt120": ("heldout", {Path(f).stem for _, f in lists["opt120"]}),
    }


def mean_ok(values):
    values = [v for v in values if v == v]
    return st.mean(values) if values else float("nan")


def wilcoxon_p(diffs):
    return wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0


def per_image(index, method, image_set, seeds, n, width, samples, metric):
    """{sample: mean over seeds}"""
    out = {}
    for s in samples:
        values = [index[(method, image_set, seed, n, width, s)][metric] for seed in seeds]
        out[s] = mean_ok(values)
    return out


def compare(a, b):
    diffs = [a[s] - b[s] for s in a if a[s] == a[s] and b[s] == b[s]]
    if len(diffs) < 2:
        return float("nan"), float("nan"), float("nan"), len(diffs)
    return st.mean(diffs), st.stdev(diffs) / math.sqrt(len(diffs)), wilcoxon_p(diffs), len(diffs)


def gpu_of_batches(record):
    """[(gpu model, batch)] from generation.json (gpus: batches_from)"""
    marks = sorted(record.get("gpus", []), key=lambda g: g["batches_from"])
    out = []
    for i, b in enumerate(record["batches"]):
        model = next((g["model"] for g in reversed(marks) if g["batches_from"] <= i), "?")
        out.append((model, b))
    return out


def timing(out, seeds):
    rows = []
    for m in MODELS:
        per = defaultdict(lambda: [0.0, 0])
        for image_set in ("heldout", "unseen40"):
            for seed in seeds:
                path = out / "gen" / m / image_set / f"s{seed}" / "generation.json"
                for model, b in gpu_of_batches(json.loads(path.read_text())):
                    per[(model, b["n"])][0] += b["seconds"]
                    per[(model, b["n"])][1] += b["images"]
        for (model, n), (sec, images) in sorted(per.items()):
            rows.append({"method": m, "what": "batch 24, seconds per image", "gpu": model, "n": n,
                         "seconds": sec / images, "count": images})
        lat = out / "latency" / m
        if (lat / "ok").exists():
            gpu = json.loads((lat / "ok").read_text())["model"]
            batches = json.loads((lat / "generation.json").read_text())["batches"]
            for n in NS:
                secs = [b["seconds"] for b in batches if b["n"] == n]
                rows.append({"method": m, "what": "batch 1, median seconds", "gpu": gpu, "n": n,
                             "seconds": st.median(secs), "count": len(secs)})
    return rows + optimization_times()


def mtime(path):
    return os.stat(path).st_mtime


def optimization_times():
    """V2 (opt comparison runs on the Ada, alone on the GPU by the 5-min scans) and ControlSketch
    (cs_timing): the 2,000 iterations and the whole run, per host"""
    rows = []
    stamp = lambda s: time.mktime(time.strptime("2026-" + s, "%Y-%m-%d %H:%M:%S"))  # noqa: E731
    scans = defaultdict(list)
    for line in (OPT / "dist/scan.log").open():
        p = line.split()
        if len(p) >= 6:
            scans[p[3]].append((stamp(p[0] + " " + p[1]), p[5]))
    per = defaultdict(list)
    for log in glob.glob(str(OPT / "dist/worker_*.log")):
        claim = {}
        for line in open(log, errors="replace").read().replace("\r", "\n").splitlines():
            m = re.match(r"CLAIM (T(\d+)_s0)__(\S+) host=(\S+) gpu=(\S+) model=(.*) (\d\d-\d\d \S+)$", line)
            if m:
                claim[(m[1], m[3])] = (m[4], m[5], m[6], stamp(m[7]))
            m = re.match(r"DONE  (T(\d+)_s0) (\w+)/(\S+) (\d+)s", line)
            if m and (m[1], m[4]) in claim:
                host, gpu, model, t0 = claim[(m[1], m[4])]
                if "Ada" not in model:
                    continue
                seen = [u for t, u in scans[gpu] if t0 <= t <= t0 + int(m[5])]
                if not seen or not all(u.endswith("|takeix1") for u in seen):
                    continue
                d = OPT / f"runs/{m[1]}/{m[3]}/{m[4]}/{m[4]}_{m[2]}_strokes_{m[1]}"
                loop = mtime(d / "svg_to_png/iter_2000.png") - mtime(d / "svg_to_png/iter_0000.png")
                per[(host, int(m[2]))].append((loop, int(m[5])))
    for (host, n), v in sorted(per.items()):
        rows.append({"method": "V2", "what": "2,000 iterations", "gpu": f"Ada {host}", "n": n,
                     "seconds": st.mean(x[0] for x in v), "count": len(v)})
        rows.append({"method": "V2", "what": "whole run", "gpu": f"Ada {host}", "n": n,
                     "seconds": st.mean(x[1] for x in v), "count": len(v)})
    cst = OPT / "cs_timing"
    if (cst / "times.csv").exists():
        per = defaultdict(list)
        for r in csv_rows(cst / "times.csv"):
            d = cst / f"runs/{r['sample']}/{r['sample']}_{r['n']}_strokes"
            t0 = time.mktime(time.strptime(r["start"], "%Y-%m-%d %H:%M:%S"))
            end = max(mtime(p) for p in d.iterdir())
            loop = mtime(d / "svg_to_png/iter_2000.png") - mtime(d / "svg_to_png/iter_0000.png")
            per[(r["host"], int(r["n"]))].append((loop, end - t0))
        for (host, n), v in sorted(per.items()):
            rows.append({"method": "CS", "what": "2,000 iterations", "gpu": f"Ada {host}", "n": n,
                         "seconds": st.mean(x[0] for x in v), "count": len(v)})
            rows.append({"method": "CS", "what": "whole run", "gpu": f"Ada {host}", "n": n,
                         "seconds": st.mean(x[1] for x in v), "count": len(v)})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true")
    opts = parser.parse_args()
    out = EV / ("final_trial" if opts.trial else "final")
    seeds = (0,) if opts.trial else (0, 1, 2)
    summary = out / "summary"
    summary.mkdir(exist_ok=True)

    problems = check_reframe([(c, Path(f).stem) for c, f in rows_of(out / "lists/opt120.txt")])
    if problems:
        raise SystemExit("reframing / elements differ from the V2 runs:\n" + "\n".join(problems[:20]))
    records, lists = collect(out, seeds)
    write_csv(summary / "per_image.csv", [{k: r[k] for k in ("method", "set", "seed", "n", "width", "class", "sample",
                                                             *METRICS, "sketch")} for r in records])
    index = {(r["method"], r["set"], r["seed"], r["n"], r["width"], r["sample"]): r for r in records}
    gs = groups(lists)

    main_rows, comp_rows = [], []
    for g, (image_set, samples) in gs.items():
        if g == "opt120":
            continue
        for width in ("w5", "orig"):
            for n in NS:
                for m in MODELS:
                    row = {"group": g, "images": len(samples), "width": width, "n": n, "method": m}
                    for metric in METRICS:
                        means = [mean_ok([index[(m, image_set, seed, n, width, s)][metric] for s in samples])
                                 for seed in seeds]
                        row[metric] = fmt(st.mean(means), metric)
                        row[metric + "_sd"] = fmt(st.stdev(means), metric) if len(means) > 1 else ""
                    main_rows.append(row)
                for a, b in PAIRS:
                    for metric in METRICS:
                        d, se, p, k = compare(per_image(index, a, image_set, seeds, n, width, samples, metric),
                                              per_image(index, b, image_set, seeds, n, width, samples, metric))
                        comp_rows.append({"group": g, "width": width, "n": n, "a": a, "b": b, "metric": metric,
                                          "diff": d, "se": se, "p": p, "images": k})
    write_csv(summary / "main_table.csv", main_rows)
    write_csv(summary / "comparisons.csv", comp_rows)

    opt_samples = gs["opt120"][1]
    opt_rows, opt_comp = [], []
    variants = [(m, (0,), "seed 0") for m in MODELS] + [(m, seeds, f"{len(seeds)} seeds") for m in MODELS]
    variants += [("V2", (0,), "seed 0"), ("CS", (0,), "seed 0")]
    for n in NS:
        values = {}
        for m, ss, label in variants:
            image_set = "opt120" if m in ("V2", "CS") else "heldout"
            row = {"n": n, "method": m, "seeds": label, "images": len(opt_samples)}
            for metric in METRICS:
                values[(m, label, metric)] = per_image(index, m, image_set, ss, n, "w5", opt_samples, metric)
                row[metric] = fmt(mean_ok(values[(m, label, metric)].values()), metric)
            opt_rows.append(row)
        for m in MODELS:
            for other in ("V2", "CS"):
                for metric in METRICS:
                    d, se, p, k = compare(values[(m, "seed 0", metric)], values[(other, "seed 0", metric)])
                    opt_comp.append({"n": n, "a": m, "b": other, "metric": metric, "diff": d, "se": se, "p": p,
                                     "images": k})
    write_csv(summary / "opt120.csv", opt_rows)
    write_csv(summary / "opt120_comparisons.csv", opt_comp)
    times = timing(out, seeds)
    write_csv(summary / "timing.csv", times)

    md = [f"# SwiftSketch の最終評価{'（試運転）' if opts.trial else ''}", "",
          f"乱数 {len(seeds)} つ、線の太さは主表と同じ 5.0（512 px）に描き直した値（w5）。元の太さ（orig）は main_table.csv。", ""]
    for g in ("heldout", "heldout_no_bottom", "heldout_seen", "heldout_unseen", "unseen40", "unseen40_seen",
              "unseen40_unseen"):
        md += [f"## {g}（{len(gs[g][1])} 枚、w5）", "", "| n | 条件 | " + " | ".join(METRICS) + " |",
               "|---|---|" + "---|" * len(METRICS)]
        for r in main_rows:
            if r["group"] == g and r["width"] == "w5":
                md.append(f"| {r['n']} | {NAMES[r['method']]} | " + " | ".join(
                    r[k] + (f" ± {r[k + '_sd']}" if r[k + "_sd"] else "") for k in METRICS) + " |")
        md.append("")
    md += ["## 最適化との比較（120 枚、w5、SwiftSketch は乱数 0）", "", "| n | 手法 | 乱数 | " + " | ".join(METRICS) + " |",
           "|---|---|---|" + "---|" * len(METRICS)]
    for r in opt_rows:
        md.append(f"| {r['n']} | {NAMES[r['method']]} | {r['seeds']} | " + " | ".join(r[k] for k in METRICS) + " |")
    md += ["", "## 時間", "", "| 手法 | 何を | GPU | n | 秒 | 数 |", "|---|---|---|---|---|---|"]
    for r in times:
        md.append(f"| {NAMES[r['method']]} | {r['what']} | {r['gpu']} | {r['n']} | {r['seconds']:.3f} | {r['count']} |")
    (summary / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
