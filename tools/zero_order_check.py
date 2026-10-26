"""Which elements get no stroke: table order (now), plan A (length), plan C (interior), no GPU.

object_sketching_table_uniform.py --zero_order table|length|interior. For every image the
renderer is built once (get_target, load_renderer, run_one's arguments as in
table_uniform_init_check.py, n = 16, table order; masks from the cache, SAM3 never
runs), the call of semantic_init.build_semantic_initial_points is captured, and the
same call is made again with total_points = n for every n and every order. The n = 16
table-order call is checked against the renderer's own allocation.

  train  bird, cat, dog, lion: the 80 training images of draft_tables_sam3.py, the
         draft tables (configs/element_weights_draft, after the SAM3 check),
         n = 16, 24, 32, cache outputs/draft_tables_sam3/runs/_semantic_cache
  eval   the 50 evaluation images, the ten class tables, n = 16, 32, cache
         outputs/table_uniform/runs/_semantic_cache (checked against
         outputs/table_uniform/init_check)
  eval_draft_ef  the 10 elephant and fish evaluation images with the draft copies
         of their tables (configs/element_weights_draft: wrinkles, scales, markings
         excluded), to compare with eval

Per element it also records the contour left after the outline part is removed
("length"), the closed contour before ("before", object_sketching_table_uniform.
contour_lengths) and their ratio.

Writes outputs/zero_order_check/<set>/per_image/<sample>.json (resumable),
<set>/allocation.csv and summary.md.

Usage: CUDA_VISIBLE_DEVICES= python tools/zero_order_check.py train|eval|eval_draft_ef
"""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from table_uniform_init_check import CLASSES as EVAL_CLASSES, CS, SAMPLES, run_one_args  # noqa: E402
from draft_tables_sam3 import DRAFT, images as train_images  # noqa: E402

OUT = REPO / "outputs/zero_order_check"
SETS = {
    "train": {"strokes": (16, 24, 32), "cache": REPO / "outputs/draft_tables_sam3/runs/_semantic_cache",
              "extra": ["--element_weight_root", str(DRAFT), "--noun_phrase_rules", str(DRAFT / "noun_phrase_rules.json")]},
    "eval": {"strokes": (16, 32), "cache": REPO / "outputs/table_uniform/runs/_semantic_cache", "extra": []},
    "eval_draft_ef": {"strokes": (16, 32), "cache": REPO / "outputs/table_uniform/runs/_semantic_cache",
                      "extra": ["--element_weight_root", str(DRAFT)], "classes": ("elephant", "fish")},
}


class _NoSegmenter:
    def segment_parts_detailed(self, parts, **kwargs):
        raise RuntimeError(f"not in the cache, SAM3 not run here: {parts}")


def eval_images(classes=EVAL_CLASSES):
    for cls in classes:
        for target in sorted((SAMPLES / cls).glob("*.npz")):
            yield cls, target


def check_one(name, cls, target):
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    import object_sketching_table_uniform as tu
    import semantic_init
    import semantic_pipeline
    import config
    import object_sketching

    spec = SETS[name]
    semantic_pipeline._make_segmenter = lambda args, device: _NoSegmenter()
    calls = []
    build = semantic_init.build_semantic_initial_points

    def capture(**kwargs):
        calls.append(kwargs)
        return build(**kwargs)

    semantic_init.build_semantic_initial_points = capture
    tu.set_zero_order("table")
    sys.argv = ["object_sketching.py"] + run_one_args(
        target, cls, 16, OUT / name / "runs" / cls, f"{target.stem}_16_strokes_zero_order_s0", spec["cache"]) + spec["extra"]
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            args = config.parse_arguments()
            inputs, mask = object_sketching.get_target(args)
            renderer = object_sketching.load_renderer(args, inputs, mask)
    finally:
        semantic_init.build_semantic_initial_points = build
    if len(calls) != 1:
        raise RuntimeError(f"{target.stem}: {len(calls)} calls of build_semantic_initial_points")
    own = Counter(renderer.semantic_stroke_parts or [])
    result = {"sample": target.stem, "class": cls, "allocation": {}}
    for n in spec["strokes"]:
        for order in tu.ZERO_ORDERS:
            tu.set_zero_order(order)
            out = build(**dict(calls[0], total_points=n))
            parts, contours = Counter(out[2]), out[4]
            if n == 16 and order == "table" and parts != own:
                raise RuntimeError(f"{target.stem}: recomputed n=16 {dict(parts)} != renderer {dict(own)}")
            elements = [p for p in contours if p != "outline"]
            lengths = {p: sum(semantic_init._polyline_length(c["points"], closed=c["closed"])
                              for c in contours[p]) for p in elements}
            before = {p: sum(semantic_init._polyline_length(c, closed=True) for c in
                             semantic_init._find_contours(out[3][p], calls[0]["min_perimeter"])) for p in elements}
            result["allocation"][f"{n}_{order}"] = {
                "K": len(elements),
                "n_strokes": {p: parts.get(p, 0) for p in ["outline"] + elements},
                "zero": [p for p in elements if parts.get(p, 0) == 0],
                "length": {p: round(v, 1) for p, v in lengths.items()},
                "before": {p: round(v, 1) for p, v in before.items()},
                "ratio": {p: round(lengths[p] / before[p], 4) if before[p] > 0 else 0.0 for p in elements},
            }
    tu.set_zero_order("table")
    return result


def summarize(name):
    spec = SETS[name]
    orders = ("table", "length", "interior")
    rows, md = [], [f"# 0 本になる要素：表の順（table）・輪郭の長さ順（length、案 A）・比の順（interior、案 C）— {name}", ""]
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / name / "per_image").glob("*.json"))]
    for r in records:
        for n in spec["strokes"]:
            alloc = {o: r["allocation"][f"{n}_{o}"] for o in orders}
            a = alloc["table"]
            elements = list(a["n_strokes"])
            row = {"class": r["class"], "image": r["sample"], "n": n, "K": a["K"]}
            for o in orders:
                row[f"zero_{o}"] = len(alloc[o]["zero"])
            for o in orders:
                row[f"zero_elements_{o}"] = "|".join(alloc[o]["zero"])
            for o in orders[1:]:
                row[f"moved_{o}"] = sum(max(alloc[o]["n_strokes"][e] - a["n_strokes"][e], 0) for e in elements)
                row[f"differs_{o}"] = row[f"moved_{o}"] > 0
            for o in orders:
                row[o] = "|".join(f"{e}:{alloc[o]['n_strokes'][e]}" for e in elements)
            row["contour_left_px"] = "|".join(f"{e}:{a['length'][e]:.0f}" for e in elements if e != "outline")
            row["contour_before_px"] = "|".join(f"{e}:{a['before'][e]:.0f}" for e in elements if e != "outline")
            row["ratio"] = "|".join(f"{e}:{a['ratio'][e]:.3f}" for e in elements if e != "outline")
            rows.append(row)
    with (OUT / name / "allocation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md += ["| class | n | 画像 | K の平均 | 0 本の要素（合計） | 変わる画像 length | 移る本数 length "
           "| 変わる画像 interior | 移る本数 interior |",
           "|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for row in rows:
        groups.setdefault((row["class"], row["n"]), []).append(row)
    for n in spec["strokes"]:
        groups.setdefault(("全体", n), []).extend(row for row in rows if row["n"] == n)
    for (cls, n), g in sorted(groups.items(), key=lambda x: (x[0][0] == "全体", x[0][0], x[0][1])):
        assert all(r["zero_table"] == r[f"zero_{o}"] for r in g for o in orders)
        md.append(f"| {cls} | {n} | {len(g)} | {sum(r['K'] for r in g) / len(g):.2f} "
                  f"| {sum(r['zero_table'] for r in g)} "
                  f"| {sum(r['differs_length'] for r in g)} | {sum(r['moved_length'] for r in g)} "
                  f"| {sum(r['differs_interior'] for r in g)} | {sum(r['moved_interior'] for r in g)} |")
    md += ["", "## 0 本になった要素（要素：画像の数）", "", "| class | n | table | length | interior |",
           "|---|---|---|---|---|"]
    for (cls, n), g in sorted(groups.items()):
        if cls == "全体":
            continue
        counts = [Counter(e for r in g for e in r[f"zero_elements_{o}"].split("|") if e) for o in orders]
        if any(counts):
            md.append(f"| {cls} | {n} | " + " | ".join(", ".join(f"{e}: {k}" for e, k in c.most_common()) for c in counts) + " |")
    md += ["", f"## 比（外形から 4 px 以内を除いた後の輪郭 ÷ 除く前の輪郭）の平均、n = {spec['strokes'][0]}",
           "", "K に残った画像だけの平均。括弧は K に残った画像の数。", "", "| class | 要素（比の平均、画像の数） |", "|---|---|"]
    ratios = {}
    for r in records:
        a = r["allocation"][f"{spec['strokes'][0]}_table"]
        for e, v in a["ratio"].items():
            ratios.setdefault(r["class"], {}).setdefault(e, []).append(v)
    for cls, per in ratios.items():
        md.append(f"| {cls} | " + ", ".join(f"{e} {sum(v) / len(v):.2f}（{len(v)}）"
                                            for e, v in sorted(per.items(), key=lambda x: -sum(x[1]) / len(x[1]))) + " |")
    (OUT / name / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=list(SETS))
    opts = parser.parse_args()
    items = train_images() if opts.set == "train" else eval_images(SETS[opts.set].get("classes", EVAL_CLASSES))
    sys.path.insert(0, str(CS))
    import object_sketching_table_uniform as tu
    for cls, target in items:
        out = OUT / opts.set / "per_image" / f"{target.stem}.json"
        if out.is_file():
            done = json.loads(out.read_text(encoding="utf-8"))["allocation"]
            if all(f"{n}_{o}" in done and "ratio" in done[f"{n}_{o}"]
                   for n in SETS[opts.set]["strokes"] for o in tu.ZERO_ORDERS):
                continue
        result = check_one(opts.set, cls, target)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.rename(out)
        print(target.stem, {k: v["zero"] for k, v in result["allocation"].items()}, flush=True)
    summarize(opts.set)


if __name__ == "__main__":
    main()
