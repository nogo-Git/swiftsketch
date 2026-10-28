"""Main table with the v2 class tables (outputs/main_v2), next to ControlSketch, D0b and C2.

    V2         object_sketching_table_v2.py: the v2 tables, w_k = 1/K, --zero_order
               interior, reference gamma outline 1 / elements 1/K (run_main_v2_dist.sh)
    KMgeoV2    + geometry loss: ControlSketch's K-Means init + the geometry loss, the
               reference gamma of the v2 tables
    CS         ControlSketch (v2_kmeans_p4), seeds 0-2, run on A5000 / A4000
    D0b        D0b v2 (v2_d0b_s0 for seed 0, v2_d0b_p3 for seeds 1-2), run on A5000 / A4000
    C2         uniform weights, n = 16, seed 0 (outputs/review_c2c3)

Metrics as in Table 1 and the review (F4, P4, R4, Recognition, DreamSIM, MS-SSIM,
skel_px = the line amount), plus the part recall of tools/part_recall_c2.py on one
reference for every method: the elements of the V2 run (the v2 table, walls
included for house) and their SAM3 masks from outputs/main_v2/runs/_semantic_cache,
the outline from the SDXL mask.

    R_out      share of the outline pixels within 4 px of the thinned sketch
    R_elem     unweighted mean over the elements of the same share for each element
               contour (mask boundary minus the pixels within 4 px of the outline;
               elements with fewer than MIN_PX contour pixels are left out)

Main table: per (method, n), the mean over the 3 seeds of the 50-image means and
the sample SD (ddof = 1) of those 3 means, rounded once (half up, from the exact
value). Differences: per image the mean over seeds of V2 - X, then mean, SE over
the 50 images and the two-sided Wilcoxon signed-rank p (as compare_kmeans_d0b_v2.py).
Seed 0 / n = 16 comparisons (V2 vs C2 and D0b, KMgeoV2 vs V2) are paired over the
50 images of that run.

Also: K and the elements with 0 strokes per n (from meta.json), the GPU and time
of every run (dist/claims), and the zip of the horse_3 / horse_10 outputs and the
50-image sheets.

Writes outputs/main_v2/summary/{main_table.csv, per_image.csv, comparisons.csv,
allocation.csv, gpu_runs.csv, summary.md} and outputs/main_v2/figures_n16.zip.

Usage: python tools/summarize_main_v2.py
"""

import csv
import glob
import io
import json
import statistics as st
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_e3_table1_rounding import half_up  # noqa: E402
from make_review_c2c3_figure import to_original  # noqa: E402
from measure_edge_prf import INK_THRESHOLD, load_ink  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis"
BASE = ROOT / "outputs/main_v2"
A = BASE / "analysis"
OUT = BASE / "summary"
ZIP = BASE / "figures_n16.zip"
SAMPLES = ROOT / "SDXL_samples"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
SIGMA = 4.0
MIN_PX = 30
METRICS = ("F4", "P4", "R4", "Recognition", "DreamSIM", "MS-SSIM", "skel_px", "R_out", "R_elem")
ZIP_BYTES = 20 * 1000 * 1000


def sources(method, n, seed):
    """(scores CSV, edge P/R/F CSV, perceptual JSON, eval inputs CSV, tag)."""
    if method in ("V2", "KMgeoV2"):
        tag = f"{method}_n{n}_s{seed}"
        return (A / f"{tag}_eval/{tag}_scores.csv", A / f"{tag}_edge_prf.csv",
                A / f"perceptual/{tag}.json", A / f"{tag}_eval_inputs/{tag}.csv", tag)
    if method == "C2":
        tag, base = f"C2_n{n}_s{seed}", ROOT / "outputs/review_c2c3/analysis"
        return (base / f"C2_eval/{tag}_scores.csv", base / "C2_edge_prf.csv",
                base / f"perceptual/{tag}.json", base / f"C2_eval_inputs/{tag}.csv", tag)
    if method == "CS":
        tag, prefix = f"KM_n{n}_s{seed}", "v2_kmeans_p4"
    else:
        tag, prefix = f"D0b_n{n}_s{seed}", "v2_d0b_s0" if seed == 0 else "v2_d0b_p3"
    return (ANALYSIS / f"{prefix}_eval/{tag}_scores.csv", ANALYSIS / f"{prefix}_edge_prf.csv",
            ANALYSIS / f"perceptual_v2/{tag}_dreamsim.json", ANALYSIS / f"{prefix}_eval_inputs/{tag}.csv", tag)


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def run_dir(root, cls, sample):
    found = glob.glob(str(root / cls / sample / "*/meta.json"))
    if len(found) != 1:
        raise SystemExit(f"{root}/{cls}/{sample}: {len(found)} runs")
    return Path(found[0]).parent


class Reference:
    """Outline and element contours of one image, from its V2_n16_s0 run (cached)."""

    def __init__(self):
        self.cache = {}

    def __call__(self, cls, sample):
        if sample not in self.cache:
            run = run_dir(BASE / "runs/V2_n16_s0", cls, sample)
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            config = np.load(run / "config.npy", allow_pickle=True).item()
            masks = np.load(BASE / "runs/_semantic_cache" / meta["cache_hash"]
                            / f"masks_{meta['segmentation_key']}.npz")
            names = list(masks["names"])
            fg = np.load(SAMPLES / cls / f"{sample}.npz", allow_pickle=True)["mask"] > 0
            outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
            near_outline = distance_transform_edt(~outline) <= SIGMA
            contours = {}
            for part in meta["effective_parts"]:
                if part["name"] == "outline" or part["name"] not in names:
                    continue  # an element without a mask has no contour
                mask = to_original(masks[f"mask_{names.index(part['name']):04d}"], config)
                edge = mask & ~binary_erosion(mask, np.ones((3, 3), dtype=bool))
                contour = edge & ~near_outline
                if contour.sum() >= MIN_PX:
                    contours[part["name"]] = contour
            self.cache[sample] = (outline, contours)
        return self.cache[sample]


def load(method, n, seed, reference):
    """{sample_id: {metric: value, sketch, class}}."""
    scores, prf, perceptual, inputs, tag = sources(method, n, seed)
    out = {r["sample_id"]: {"sketch": r["sketch_image"], "Recognition": float(r["recognition_score"])}
           for r in rows_of(scores)}
    for r in rows_of(prf):
        if r["condition"] == tag and float(r["sigma"]) == 4.0:
            out[r["sample_id"]].update(F4=float(r["f_score"]), P4=float(r["precision"]),
                                       R4=float(r["recall"]), skel_px=int(r["n_sketch_px"]))
    for r in json.loads(perceptual.read_text(encoding="utf-8"))["results"]:
        item = out[r["sample_id"]]
        if r["xdog_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {r['sample_id']}: perceptual JSON is for another sketch")
        item.update(DreamSIM=r["dreamsim_distance"], **{"MS-SSIM": r["ms_ssim"]})
    for r in rows_of(inputs):
        item = out[r["sample_id"]]
        if r["sketch_image"] != item["sketch"]:
            raise SystemExit(f"{tag} {r['sample_id']}: eval inputs are for another sketch")
        outline, contours = reference(r["class_name"], r["sample_id"])
        ink = load_ink(Path(item["sketch"]), INK_THRESHOLD, True)
        if ink.shape != outline.shape:
            raise SystemExit(f"{tag} {r['sample_id']}: sketch {ink.shape} vs mask {outline.shape}")
        near_ink = distance_transform_edt(~ink) <= SIGMA
        item["class"] = r["class_name"]
        item["R_out"] = float((outline & near_ink).sum() / outline.sum())
        item["R_elem"] = (st.mean(float((c & near_ink).sum() / c.sum()) for c in contours.values())
                          if contours else float("nan"))
    if len(out) != 50 or any(m not in v for v in out.values() for m in METRICS):
        raise SystemExit(f"{tag}: incomplete ({len(out)} images)")
    return out


def wilcoxon_p(diffs):
    return wilcoxon(diffs).pvalue if any(d != 0 for d in diffs) else 1.0


def paired(a_runs, b_runs, metric):
    """Per image the mean over the runs of a - b; mean, SE (50 images), Wilcoxon p."""
    keys = sorted(a_runs[0])
    diffs = [st.mean(a[k][metric] - b[k][metric] for a, b in zip(a_runs, b_runs)) for k in keys]
    diffs = [d for d in diffs if d == d]  # R_elem: images without an element contour
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5, wilcoxon_p(diffs), len(diffs)


def image_mean(run, metric):
    return st.mean(v[metric] for v in run.values() if v[metric] == v[metric])


def digits(metric):
    return 1 if metric == "skel_px" else 3


def allocation():
    """Rows (n, image, K, zero elements) of the V2 runs, seed 0 (the allocation does not depend on the seed)."""
    rows = []
    for n in NS:
        for meta_path in sorted(glob.glob(str(BASE / f"runs/V2_n{n}_s0/*/*/*/meta.json"))):
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            parts = [p for p in meta["effective_parts"] if p["name"] != "outline"]
            seeds = []
            for seed in SEEDS[1:]:
                other = json.loads(Path(meta_path.replace(f"V2_n{n}_s0", f"V2_n{n}_s{seed}")).read_text(encoding="utf-8"))
                seeds.append([(p["name"], p["n_strokes"]) for p in other["effective_parts"]])
            same = all(s == [(p["name"], p["n_strokes"]) for p in meta["effective_parts"]] for s in seeds)
            rows.append({"n": n, "class": meta["class"], "image": meta["image_id"], "K": len(parts),
                         "outline_strokes": meta["effective_parts"][0]["n_strokes"],
                         "strokes": "|".join(f"{p['name']}:{p['n_strokes']}" for p in parts),
                         "zero": "|".join(p["name"] for p in parts if p["n_strokes"] == 0),
                         "no_mask": "|".join(p["name"] for p in parts if not p["has_mask"]),
                         "same_over_seeds": same})
    return rows


def gpu_runs():
    rows = []
    for info_path in sorted((BASE / "dist/claims").glob("*/info")):
        info = dict(line.split("=", 1) for line in info_path.read_text().splitlines() if "=" in line)
        done = info_path.with_name("done")
        if done.is_file():
            info.update(dict(line.split("=", 1) for line in done.read_text().splitlines() if "=" in line))
        tag, sample = info_path.parent.name.split("__")
        rows.append({"tag": tag, "image": sample, "host": info["host"], "gpu_index": info["gpu_index"],
                     "gpu": info["gpu"], "model": info["model"], "start": info["start"],
                     "end": info.get("end", ""), "seconds": info.get("seconds", "")})
    return rows


def side_by_side(paths, labels, size=320):
    im = Image.new("RGB", (size * len(paths), size + 18), "white")
    draw = ImageDraw.Draw(im)
    for i, (p, label) in enumerate(zip(paths, labels)):
        im.paste(Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS), (i * size, 18))
        draw.text((i * size + 4, 3), label, fill=(0, 0, 0))
    return im


def png(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def write_zip(runs):
    """horse_3 / horse_10 (input, V2 seeds 0-2, C2, D0b, CS at n = 16) and the 50-image sheets."""
    files = {}
    for sample in ("horse_3", "horse_10"):
        v2 = [runs[("V2", 16, s)][sample]["sketch"] for s in SEEDS]
        paths = [str(Path(v2[0]).parent / "input.png"), *v2, runs[("C2", 16, 0)][sample]["sketch"],
                 runs[("D0b", 16, 0)][sample]["sketch"], runs[("CS", 16, 0)][sample]["sketch"]]
        labels = ["input", "V2 s0", "V2 s1", "V2 s2", "C2 s0", "D0b s0", "ControlSketch s0"]
        files[f"{sample}_n16.png"] = png(side_by_side(paths, labels))
    for method in ("V2", "KMgeoV2"):
        run = runs[(method, 16, 0)]
        keys = sorted(run, key=lambda k: (run[k]["class"], int(k.rsplit("_", 1)[1])))
        tile, cols = 200, 10
        sheet = Image.new("RGB", (cols * tile, (len(keys) + cols - 1) // cols * (tile + 14)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, k in enumerate(keys):
            x, y = i % cols * tile, i // cols * (tile + 14)
            sheet.paste(Image.open(run[k]["sketch"]).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y + 14))
            draw.text((x + 3, y + 1), k, fill=(0, 0, 0))
        files[f"sheet_{method}_n16_s0.png"] = png(sheet)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    if ZIP.stat().st_size > ZIP_BYTES:
        raise SystemExit(f"{ZIP} is larger than 20 MB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = Reference()
    keys = [(m, n, s) for m in ("V2", "CS", "D0b") for n in NS for s in SEEDS]
    keys += [("C2", 16, 0), ("KMgeoV2", 16, 0)]
    runs = {k: load(*k, reference) for k in keys}
    md = ["# 主表の測り直し（v2 の表、評価画像 50 枚）", ""]

    # main table
    table, comparisons = [], []
    md += ["## 主表（乱数 3 つの平均 ± 標本標準偏差（ddof=1）、丸めは最後に 1 回）", "",
           "| n | 指標 | ControlSketch | D0b | 新しい手法（V2） | V2 − D0b（p） | V2 − ControlSketch（p） |",
           "|---|---|---|---|---|---|---|"]
    for n in NS:
        for metric in METRICS:
            cells = {}
            for method in ("CS", "D0b", "V2"):
                per_seed = [image_mean(runs[(method, n, s)], metric) for s in SEEDS]
                mean, sd = st.mean(per_seed), st.stdev(per_seed)
                table.append({"n": n, "metric": metric, "method": method, "mean": mean, "sd": sd,
                              **{f"seed{s}": v for s, v in zip(SEEDS, per_seed)}})
                cells[method] = f"{half_up(mean, digits(metric))} ± {half_up(sd, digits(metric))}"
            diffs = {}
            for other in ("D0b", "CS"):
                d, se, p, count = paired([runs[("V2", n, s)] for s in SEEDS],
                                         [runs[(other, n, s)] for s in SEEDS], metric)
                comparisons.append({"comparison": f"V2 - {other}", "n": n, "seeds": "0-2", "metric": metric,
                                    "diff": d, "se50": se, "p": p, "images": count})
                diffs[other] = f"{'+' if d >= 0 else ''}{half_up(d, digits(metric))}（{p:.2g}）"
            md.append(f"| {n} | {metric} | {cells['CS']} | {cells['D0b']} | {cells['V2']} "
                      f"| {diffs['D0b']} | {diffs['CS']} |")
    md += ["", "- ControlSketch と D0b は、A5000 / A4000 で実行したもの（新しい手法は合格した 16 台、"
           "RTX 6000 Ada・A6000・A5000・A4000）。",
           "- 差は、画像ごとに乱数 3 つで平均した差の 50 枚の平均。p は Wilcoxon signed-rank（two-sided、画像ごとの対応）。",
           "- R_out：外形の再現率。R_elem：構成要素の再現率（要素の重みなしの平均）。参照はどの手法も同じ"
           f"（v2 の表の要素の SAM 3 のマスク、輪郭が {MIN_PX} 画素未満の要素は除く）。", ""]

    # seed 0, n = 16
    for title, a, others in (("n=16・乱数 0：V2 と C2・D0b", "V2", ("C2", "D0b")),
                             ("＋幾何（乱数 0・n=16）：＋幾何 − V2", "KMgeoV2", ("V2",))):
        md += [f"## {title}", "", "| 指標 | " + " | ".join([a, *others]) + " | "
               + " | ".join(f"{a} − {o}（± SE、p）" for o in others) + " |",
               "|---|" + "---|" * (1 + 2 * len(others))]
        for metric in METRICS:
            row = [half_up(image_mean(runs[(m, 16, 0)], metric), digits(metric)) for m in (a, *others)]
            for other in others:
                d, se, p, count = paired([runs[(a, 16, 0)]], [runs[(other, 16, 0)]], metric)
                comparisons.append({"comparison": f"{a} - {other}", "n": 16, "seeds": "0", "metric": metric,
                                    "diff": d, "se50": se, "p": p, "images": count})
                row.append(f"{'+' if d >= 0 else ''}{half_up(d, digits(metric))} ± "
                           f"{half_up(se, digits(metric))}（{p:.2g}）")
            md.append(f"| {metric} | " + " | ".join(row) + " |")
        md.append("")

    # allocation
    alloc = allocation()
    md += ["## K と 0 本の要素（V2、乱数 0）", ""]
    for n in NS:
        rows = [r for r in alloc if r["n"] == n]
        zeros = Counter(f"{r['class']}/{z}" for r in rows for z in r["zero"].split("|") if z)
        md.append(f"- n={n}：K の平均 {st.mean(r['K'] for r in rows):.2f}、0 本の要素 {sum(zeros.values())}"
                  + (f"（{'、'.join(f'{k} {v}' for k, v in zeros.most_common())}）" if zeros else "")
                  + ("" if all(r["same_over_seeds"] for r in rows) else "。乱数で配分が違う画像あり"))
    md += ["", "| house | n=16 | n=24 | n=32 |", "|---|---|---|---|"]
    for image in sorted({r["image"] for r in alloc if r["class"] == "house"}, key=lambda s: int(s.split("_")[1])):
        cells = [next(r for r in alloc if r["image"] == image and r["n"] == n) for n in NS]
        md.append(f"| {image}（K={cells[0]['K']}） | "
                  + " | ".join(f"外形 {c['outline_strokes']}、{c['strokes'].replace('|', ' ')}" for c in cells) + " |")
    md.append("")

    # GPU
    gpu = gpu_runs()
    by_model = defaultdict(list)
    for r in gpu:
        if r["seconds"]:
            by_model[r["model"]].append(int(r["seconds"]))
    md += ["## GPU（dist/claims、1 回あたり）", "", "| 機種 | 回数 | 平均（分） | 中央値（分） |", "|---|---|---|---|"]
    md += [f"| {m} | {len(v)} | {st.mean(v) / 60:.1f} | {st.median(v) / 60:.1f} |" for m, v in sorted(by_model.items())]

    write_zip(runs)
    md += ["", f"zip：{ZIP.relative_to(ROOT)}（{ZIP.stat().st_size / 1e6:.1f} MB）"]

    per_image = [{"method": m, "n": n, "seed": s, "image": k, "class": v["class"], "sketch": v["sketch"],
                  **{metric: v[metric] for metric in METRICS}} for (m, n, s), run in runs.items() for k, v in run.items()]
    for name, rows in (("main_table", table), ("comparisons", comparisons), ("per_image", per_image),
                       ("allocation", alloc), ("gpu_runs", gpu)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
