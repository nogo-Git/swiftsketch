"""The v2 class tables up to the initial placement, compared with C2 (no GPU, no SAM3, no Qwen).

As tools/zero_order_check.py: per image the renderer is built once at n = 16 (get_target,
load_renderer, run_one's arguments; masks and the Qwen enumeration from the caches),
the call of semantic_init.build_semantic_initial_points is captured and made again with
total_points = 16, 24, 32.

  c2       the 50 evaluation images, C2 (object_sketching_uniform.py: the table and Qwen
           elements, w_k = 1/K, table order), cache outputs/review_c2c3/runs/_semantic_cache.
           n = 16 and 32 are checked against the meta.json of the C2 runs.
  eval     the 50 evaluation images, object_sketching_table_v2.py --zero_order interior
           (configs/element_weights_v2), cache outputs/table_uniform/runs/_semantic_cache.
           An element whose mask the cache lacks (house/walls, never segmented on the
           evaluation images because configs/mask_verification.json marked it unreliable)
           is recorded under missing_masks, and the image is done again without it
           (provisional: the old verification file) so the other numbers still exist.
  confirm  the 120 confirmation images of the six training classes, the same v2 run,
           cache outputs/confirm_tables_sam3/runs/_semantic_cache.

Writes outputs/tables_v2_init_check/<set>/per_image/<sample>.json (resumable) and, with
"summary", summary.md and the csv files.

Usage: CUDA_VISIBLE_DEVICES= python tools/tables_v2_init_check.py c2|eval|confirm|summary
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

OUT = REPO / "outputs/tables_v2_init_check"
V2 = REPO / "configs/element_weights_v2"
STROKES = (16, 24, 32)
C2_META = {16: REPO / "outputs/review_c2c3/runs/C2_n16_s0", 32: REPO / "outputs/review_c2c3/c2_n32/runs/C2_n32_s0"}
CACHES = {"c2": REPO / "outputs/review_c2c3/runs/_semantic_cache",
          "eval": REPO / "outputs/table_uniform/runs/_semantic_cache",
          "confirm": REPO / "outputs/confirm_tables_sam3/runs/_semantic_cache"}
TRAIN_CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")


class MissingMask(RuntimeError):
    pass


MISSING = []


class _NoSegmenter:
    """semantic_pipeline catches the error and goes on with the outline only, so the
    names are also kept in MISSING for capture_once to see."""

    def segment_parts_detailed(self, parts, **kwargs):
        MISSING.extend(parts)
        raise MissingMask(list(parts))


def items(name):
    if name == "confirm":
        from confirm_tables_sam3 import images
        return [(cls, t) for cls, t in images() if cls in TRAIN_CLASSES]
    return [(cls, t) for cls in EVAL_CLASSES for t in sorted((SAMPLES / cls).glob("*.npz"))]


def c2_meta(n, cls, sample):
    metas = sorted((C2_META[n] / cls / sample).glob("*/meta.json"))
    if len(metas) != 1:
        raise FileNotFoundError(f"C2 n{n} {sample}: {len(metas)} meta.json")
    rows = json.loads(metas[0].read_text(encoding="utf-8"))["effective_parts"]
    return {r["name"]: r["n_strokes"] for r in rows}


def capture_once(name, cls, target, extra):
    import semantic_init
    import semantic_pipeline
    import config
    import object_sketching

    semantic_pipeline._make_segmenter = lambda args, device: _NoSegmenter()
    calls = []
    build = semantic_init.build_semantic_initial_points

    def capture(**kwargs):
        calls.append(kwargs)
        return build(**kwargs)

    semantic_init.build_semantic_initial_points = capture
    sys.argv = ["object_sketching.py"] + run_one_args(
        target, cls, 16, OUT / name / "runs" / cls, f"{target.stem}_16_strokes_v2check_s0", CACHES[name]) + extra
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            args = config.parse_arguments()
            inputs, mask = object_sketching.get_target(args)
            renderer = object_sketching.load_renderer(args, inputs, mask)
    finally:
        semantic_init.build_semantic_initial_points = build
    if MISSING:
        missing = list(MISSING)
        MISSING.clear()
        raise MissingMask(missing)
    if len(calls) != 1:
        raise RuntimeError(f"{target.stem}: {len(calls)} calls of build_semantic_initial_points")
    return calls[0], Counter(renderer.semantic_stroke_parts or []), build


def check_one(name, cls, target):
    sys.path.insert(0, str(CS))
    os.chdir(CS)
    import element_weight_table
    result = {"sample": target.stem, "class": cls, "missing_masks": [], "allocation": {}}
    if name == "c2":
        import object_sketching_uniform  # noqa: F401  (w_k = 1/K over the table and Qwen elements)
        call, own, build = capture_once(name, cls, target, [])
        order = None
    else:
        import object_sketching_table_v2 as v2
        tu = v2.table_uniform
        # captured in table order (the capture adds a frame between allocate_elements and
        # build_semantic_initial_points), checked against the renderer, then made again in interior order
        tu.set_zero_order("table")
        extra = v2.default_arguments([])
        try:
            call, own, build = capture_once(name, cls, target, extra)
        except MissingMask as missing:
            result["missing_masks"] = missing.args[0]
            element_weight_table.DEFAULT_VERIFICATION_PATH = REPO / "configs/mask_verification.json"
            try:
                call, own, build = capture_once(name, cls, target, extra)
            finally:
                element_weight_table.DEFAULT_VERIFICATION_PATH = V2 / "mask_verification.json"
        order = "interior"
        own_table = build(**dict(call, total_points=16))
        if Counter(own_table[2]) != own:
            raise RuntimeError(f"{target.stem}: recomputed n=16 table order != renderer {dict(own)}")
        tu.set_zero_order(order)
    import semantic_init
    for n in STROKES:
        out = build(**dict(call, total_points=n))
        parts = Counter(out[2])
        if n == 16 and order is None and parts != own:
            raise RuntimeError(f"{target.stem}: recomputed n=16 {dict(parts)} != renderer {dict(own)}")
        # every element of the run (effective_parts of object_sketching.py), also one
        # with no contour left after the outline overlap is removed (no_contour)
        elements = [p for p in semantic_init.parse_semantic_parts(call["parts_text"]) if p != "outline"]
        strokes = {p: parts.get(p, 0) for p in ["outline"] + elements}
        no_contour = [p for p in elements if p not in out[4]]
        if name == "c2" and n in C2_META:
            meta = c2_meta(n, cls, target.stem)
            if meta != strokes:
                raise RuntimeError(f"{target.stem}: C2 n={n} recomputed {strokes} != meta {meta}")
        result["allocation"][str(n)] = {"K": len(elements), "n_strokes": strokes,
                                        "zero": [p for p in elements if strokes[p] == 0], "no_contour": no_contour}
    result["zero_order"] = order
    return result


def load(name):
    return {json.loads(p.read_text(encoding="utf-8"))["sample"]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((OUT / name / "per_image").glob("*.json"))}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary():
    c2, ev, conf = load("c2"), load("eval"), load("confirm")
    md = ["# v2 の表の初期配置（GPU なし）：評価画像 50 枚で C2 と比べる、確認用の画像 120 枚の K と 0 本の要素", "",
          "v2 = `object_sketching_table_v2.py --zero_order interior`（configs/element_weights_v2、w_k = 1/K）。"
          "C2 = `object_sketching_uniform.py`（表と Qwen の要素、w_k = 1/K、表の順）。"
          "C2 の n = 16・32 は C2 の実行の meta.json と一致することを確かめた。n = 24 は同じ呼び出しを n = 24 でやり直した値。", ""]
    missing = {s: r["missing_masks"] for s, r in ev.items() if r["missing_masks"]}
    if missing:
        md += ["**キャッシュにマスクがない要素（SAM 3 が要る）**：" + "、".join(f"{s}: {', '.join(m)}" for s, m in missing.items())
               + "。これらの画像の数値は、その要素を除いた暫定の値。", ""]
    rows = []
    for s, v in ev.items():
        c = c2[s]
        for n in STROKES:
            a, b = c["allocation"][str(n)], v["allocation"][str(n)]
            ca, va = a["n_strokes"], b["n_strokes"]
            elements = list(dict.fromkeys(list(ca) + list(va)))
            moved = sum(max(va.get(e, 0) - ca.get(e, 0), 0) for e in elements)
            rows.append({"class": v["class"], "image": s, "n": n, "K_C2": a["K"], "K_v2": b["K"],
                         "removed": "|".join(e for e in ca if e not in va), "added": "|".join(e for e in va if e not in ca),
                         "differs": moved > 0, "moved": moved,
                         "zero_C2": "|".join(e for e in a["zero"] if e not in a["no_contour"]),
                         "zero_v2": "|".join(e for e in b["zero"] if e not in b["no_contour"]),
                         "no_contour_C2": "|".join(a["no_contour"]), "no_contour_v2": "|".join(b["no_contour"]),
                         "provisional_missing": "|".join(v["missing_masks"]),
                         "C2": "|".join(f"{e}:{k}" for e, k in ca.items()), "v2": "|".join(f"{e}:{k}" for e, k in va.items())})
    write_csv(OUT / "eval_vs_c2.csv", rows)
    md += ["## 評価画像 50 枚：C2 との比較", "",
           "| n | K の平均 C2 → v2 | K が変わる画像 | 配分が変わる画像 | 移る本数（合計） | 移る本数（変わる画像の平均） | 0 本の要素 C2 → v2（合計） |",
           "|---|---|---|---|---|---|---|"]
    for n in STROKES:
        g = [r for r in rows if r["n"] == n]
        d = [r for r in g if r["differs"]]
        md.append(f"| {n} | {sum(r['K_C2'] for r in g) / len(g):.2f} → {sum(r['K_v2'] for r in g) / len(g):.2f} "
                  f"| {sum(r['K_C2'] != r['K_v2'] for r in g)} | {len(d)}/{len(g)} | {sum(r['moved'] for r in g)} "
                  f"| {sum(r['moved'] for r in d) / max(len(d), 1):.2f} "
                  f"| {sum(len(r['zero_C2'].split('|')) if r['zero_C2'] else 0 for r in g)} → "
                  f"{sum(len(r['zero_v2'].split('|')) if r['zero_v2'] else 0 for r in g)} |")
    md += ["", "### クラスごと（K の平均 C2 → v2、配分が変わる画像 n=16/24/32、v2 で除かれた・加わった要素）", "",
           "| class | K | 変わる画像 | C2 にあって v2 にない（画像の数） | v2 にあって C2 にない |", "|---|---|---|---|---|"]
    for cls in EVAL_CLASSES:
        g = [r for r in rows if r["class"] == cls]
        g16 = [r for r in g if r["n"] == 16]
        rem = Counter(e for r in g16 for e in r["removed"].split("|") if e)
        add = Counter(e for r in g16 for e in r["added"].split("|") if e)
        md.append(f"| {cls} | {sum(r['K_C2'] for r in g16) / len(g16):.1f} → {sum(r['K_v2'] for r in g16) / len(g16):.1f} "
                  f"| {'/'.join(str(sum(r['differs'] for r in g if r['n'] == n)) for n in STROKES)} "
                  f"| {', '.join(f'{e}: {k}' for e, k in rem.most_common())} | {', '.join(f'{e}: {k}' for e, k in add.most_common())} |")
    md += ["", "### 0 本になる要素（要素：画像の数）", "",
           "配分で 0 本になる要素だけ。外形から 4 px 以内を除くと輪郭が残らない要素（どの n でも 0 本）は別の表。", "",
           "| class | n | C2 | v2 |", "|---|---|---|---|"]
    for cls in EVAL_CLASSES:
        for n in STROKES:
            g = [r for r in rows if r["class"] == cls and r["n"] == n]
            zc = Counter(e for r in g for e in r["zero_C2"].split("|") if e)
            zv = Counter(e for r in g for e in r["zero_v2"].split("|") if e)
            if zc or zv:
                md.append(f"| {cls} | {n} | {', '.join(f'{e}: {k}' for e, k in zc.most_common())} "
                          f"| {', '.join(f'{e}: {k}' for e, k in zv.most_common())} |")
    md += ["", "### 輪郭が残らない要素（外形と重なる。どの n でも 0 本、要素：画像の数）", "", "| class | C2 | v2 |", "|---|---|---|"]
    for cls in EVAL_CLASSES:
        g = [r for r in rows if r["class"] == cls and r["n"] == 16]
        zc = Counter(e for r in g for e in r["no_contour_C2"].split("|") if e)
        zv = Counter(e for r in g for e in r["no_contour_v2"].split("|") if e)
        if zc or zv:
            md.append(f"| {cls} | {', '.join(f'{e}: {k}' for e, k in zc.most_common())} "
                      f"| {', '.join(f'{e}: {k}' for e, k in zv.most_common())} |")
    crow = []
    for s, v in conf.items():
        for n in STROKES:
            b = v["allocation"][str(n)]
            crow.append({"class": v["class"], "image": s, "n": n, "K": b["K"],
                         "zero": "|".join(e for e in b["zero"] if e not in b["no_contour"]),
                         "no_contour": "|".join(b["no_contour"]),
                         "v2": "|".join(f"{e}:{k}" for e, k in b["n_strokes"].items())})
    write_csv(OUT / "confirm.csv", crow)
    md += ["", "## 確認用の画像（学習用の 6 クラス × 20 枚）：v2 の K と 0 本になる要素", "",
           "配分で 0 本になる要素と、輪郭が残らない要素（どの n でも 0 本）を分けた。", "",
           "| class | K の平均（最小〜最大） | 配分で 0 本の要素がある画像 n=16/24/32 | 配分で 0 本 n=16（画像の数） | n=24 | n=32 "
           "| 輪郭が残らない |",
           "|---|---|---|---|---|---|---|"]
    for cls in TRAIN_CLASSES:
        g = [r for r in crow if r["class"] == cls]
        ks = [r["K"] for r in g if r["n"] == 16]
        cells = []
        for n in STROKES:
            z = Counter(e for r in g if r["n"] == n for e in r["zero"].split("|") if e)
            cells.append(", ".join(f"{e}: {k}" for e, k in z.most_common()) or "なし")
        md.append(f"| {cls} | {sum(ks) / len(ks):.1f}（{min(ks)}〜{max(ks)}） "
                  f"| {'/'.join(str(sum(bool(r['zero']) for r in g if r['n'] == n)) for n in STROKES)} | " + " | ".join(cells)
                  + " | " + (", ".join(f"{e}: {k}" for e, k in Counter(
                      e for r in g if r["n"] == 16 for e in r["no_contour"].split("|") if e).most_common()) or "なし") + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["c2", "eval", "confirm", "summary"])
    opts = parser.parse_args()
    if opts.set == "summary":
        return summary()
    for cls, target in items(opts.set):
        out = OUT / opts.set / "per_image" / f"{target.stem}.json"
        if out.is_file():
            continue
        result = check_one(opts.set, cls, target)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.rename(out)
        print(opts.set, target.stem, {n: a["zero"] for n, a in result["allocation"].items()},
              result["missing_masks"] or "", flush=True)


if __name__ == "__main__":
    main()
