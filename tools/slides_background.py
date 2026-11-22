"""研究会のスライドの「研究背景 (2/2)」と「限界と今後の課題」の画像（GPU なし、既存の出力だけ）。

元：outputs/main_v2 の V2（outputs/main_v2/analysis/V2_n<n>_s<seed>_eval_inputs/V2_n<n>_s<seed>.csv の
run、評価に使った final_sketch.png と同じ run の final_svg.svg）、seed 0〜2、n = 32, 24, 16。

作業 1（本数を変えた例、elephant と guitar の評価画像 各 5 枚）
    一覧：1 行 = 1 画像 × 1 seed、列 = 入力 / 32 / 24 / 16（overview_<class>.png）
    基準（画像を見る前に決めた。機械的に絞る）
        1. n = 32, 24, 16 のすべてで絡まり（11/5 の turn 版 (a')_turn：svg_logs/svg_iter2000.svg、
           (a) r2 d = 6 かつ曲がりの合計 ≥ 3.0 rad、その run の SAM 3 のマスク）が 0 本
        2. 1 を満たす（画像, seed）を n = 16 の F4（主表の edge_prf、sigma 4）の高い順に
        各クラス 3 組。同じ画像は 1 組まで（seed の違う同じ絵が並ばないように）。違う画像が 3 枚に
        満たないときだけ、残りの組から F4 の高い順に埋め、same_image_fill = 1 と記す
    候補：作業 A と同じ形式（512 の SVG を線の太さそのままで 1024 px・白背景に描画、
    入力は input.png を Lanczos で 1024 に拡大）。<画像>_s<seed>_in.png、<画像>_s<seed>_v2_n<n>.{png,svg}

作業 2（「限界と今後の課題」のギター guitar_7）
    V2 n = 16 seed 0 の入力・参照輪郭（キャッシュの reference_<key>.npz の edge_mask を元の座標系に
    戻したもの、tools/make_slides_future_work.py と同じ）・出力の PNG。
    原稿の版（D0b、outputs/slides_future_work/linear_parts/guitar_7/）と並べた guitar7_compare.png。

出力：outputs/slides_kenkyukai/background/（README.md、background.zip）

Usage: python tools/slides_background.py
"""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402
from make_slides_future_work import mask_image, reference_original  # noqa: E402
from slides_candidates_example import a_turn_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai/background"
MAIN = ROOT / "outputs/main_v2"
SAMPLES = ROOT / "SDXL_samples"
OLD = ROOT / "outputs/slides_future_work/linear_parts/guitar_7"
CLASSES = ("elephant", "guitar")
SEEDS = (0, 1, 2)
NS = (32, 24, 16)
PER_CLASS = 3


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def eval_rows(n, seed):
    return {r["sample_id"]: r for r in mk.rows_of(MAIN / f"analysis/V2_n{n}_s{seed}_eval_inputs/V2_n{n}_s{seed}.csv")}


def f4_of(n, seed):
    tag = f"V2_n{n}_s{seed}"
    return {r["sample_id"]: float(r["f_score"]) for r in mk.rows_of(MAIN / f"analysis/{tag}_edge_prf.csv")
            if r["condition"] == tag and float(r["sigma"]) == 4.0}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def task1(sources):
    ev = {(n, s): eval_rows(n, s) for n in NS for s in SEEDS}
    f4 = {(n, s): f4_of(n, s) for n in NS for s in SEEDS}
    table, picks, runs = [], [], {}
    for c in CLASSES:
        images = sorted({k for k, r in ev[(16, 0)].items() if r["class_name"] == c},
                        key=lambda x: int(x.rsplit("_", 1)[1]))
        if len(images) != 5:
            raise SystemExit(f"{c}: {images}")
        fg = {i: np.load(SAMPLES / c / f"{i}.npz", allow_pickle=True)["mask"] for i in images}
        rows = []
        for i in images:
            for s in SEEDS:
                row = {"image": i, "class": c, "seed": s}
                for n in NS:
                    run = Path(ev[(n, s)][i]["sketch_image"]).parent
                    runs[(i, s, n)] = run
                    a_turn, a_r2, strokes = a_turn_of(run, MAIN / "runs/_semantic_cache", fg[i])
                    if strokes != n:
                        raise SystemExit(f"{run}: {strokes} strokes")
                    row.update({f"a_turn_n{n}": a_turn, f"a_r2_n{n}": a_r2, f"F4_n{n}": round(f4[(n, s)][i], 4)})
                if len({md5(runs[(i, s, n)] / "input.png") for n in NS}) != 1:
                    raise SystemExit(f"{i} s{s}: input.png differs between n")
                row["turn0_all"] = int(all(row[f"a_turn_n{n}"] == 0 for n in NS))
                rows.append(row)
        ranked = sorted((r for r in rows if r["turn0_all"]), key=lambda r: (-r["F4_n16"], r["image"], r["seed"]))
        chosen, seen = [], set()
        for r in ranked:
            if r["image"] not in seen and len(chosen) < PER_CLASS:
                chosen.append(r)
                seen.add(r["image"])
        filled = [r for r in ranked if r not in chosen][:PER_CLASS - len(chosen)]
        chosen += filled  # 違う画像が 3 枚に満たないときだけ、同じ画像の別の seed で埋める
        for r in rows:
            r["same_image_fill"] = int(r in filled)
            r["picked"] = int(r in chosen)
            r["rank"] = chosen.index(r) + 1 if r in chosen else ""
        table += rows
        picks += chosen

        # 一覧（30 行を 2 枚に分ける：クラスごと 15 行）
        d = OUT / "overview" / c
        d.mkdir(parents=True, exist_ok=True)
        sheet_rows = []
        for r in rows:
            i, s = r["image"], r["seed"]
            stem = f"{i}_s{s}"
            mk.input_png(runs[(i, s, 16)] / "input.png", d / f"{stem}_in.png")
            for n in NS:
                svg = runs[(i, s, n)] / "final_svg.svg"
                mk.svg_png(svg.read_text(), d / f"{stem}_v2_n{n}.png", d / f"{stem}_v2_n{n}.svg", f"{stem} n{n}")
            label = (f"{i}\nseed {s}\n絡まり {r['a_turn_n32']}/{r['a_turn_n24']}/{r['a_turn_n16']}"
                     f"\nF4(16) {r['F4_n16']:.3f}" + (f"\n候補 {r['rank']}" if r["picked"] else ""))
            sheet_rows.append((label, [d / f"{stem}_in.png"] + [d / f"{stem}_v2_n{n}.png" for n in NS]))
        mk.sheet(sheet_rows, ["入力", "32 本", "24 本", "16 本"], OUT / f"overview_{c}.png", label_w=300)

    d = OUT / "candidates"
    d.mkdir(parents=True, exist_ok=True)
    cand_rows = []
    for r in picks:
        i, s = r["image"], r["seed"]
        stem = f"{i}_s{s}"
        src = OUT / "overview" / r["class"]
        for name in [f"{stem}_in.png"] + [f"{stem}_v2_n{n}.{e}" for n in NS for e in ("png", "svg")]:
            (d / name).write_bytes((src / name).read_bytes())
        sources.append({"file": f"candidates/{stem}_in.png", "source": mk.rel(runs[(i, s, 16)] / "input.png")})
        for n in NS:
            sources.append({"file": f"candidates/{stem}_v2_n{n}.png",
                            "source": mk.rel(runs[(i, s, n)] / "final_svg.svg")})
        cand_rows.append((f"{r['class']} {r['rank']}\n{i}\nseed {s}\nF4(16) {r['F4_n16']:.3f}",
                          [d / f"{stem}_in.png"] + [d / f"{stem}_v2_n{n}.png" for n in NS]))
    mk.sheet(cand_rows, ["入力", "32 本", "24 本", "16 本"], OUT / "candidates_sheet.png", label_w=300)
    write_csv(OUT / "all_rows.csv", table)
    write_csv(OUT / "candidates.csv", picks)
    return {c: {"turn0_all": sum(r["turn0_all"] for r in table if r["class"] == c),
                "picked": [f"{r['image']} s{r['seed']}" for r in picks if r["class"] == c],
                "same_image_fill": [f"{r['image']} s{r['seed']}" for r in picks
                                    if r["class"] == c and r["same_image_fill"]]} for c in CLASSES}


def task2(sources):
    d = OUT / "guitar7"
    d.mkdir(parents=True, exist_ok=True)
    run = Path(eval_rows(16, 0)["guitar_7"]["sketch_image"]).parent
    e_map, meta, _, edge = reference_original(run)
    inp = Image.open(run / "input.png").convert("RGB")
    out = Image.open(run / "final_sketch.png").convert("RGB")
    tiles = {"v2_input": inp, "v2_reference": mask_image(e_map),
             "v2_reference_thick": mask_image(binary_dilation(e_map, np.ones((3, 3), bool))), "v2_output_n16": out}
    for k, im in tiles.items():
        if im.size != (512, 512):
            raise SystemExit(f"{k}: {im.size}")
        im.save(d / f"{k}.png")
    mk.input_png(run / "input.png", d / "v2_input_1024.png")
    mk.svg_png((run / "final_svg.svg").read_text(), d / "v2_output_n16_1024.png", d / "v2_output_n16.svg",
               "guitar_7 v2 n16")
    for k in ("v2_input", "v2_input_1024"):
        sources.append({"file": f"guitar7/{k}.png", "source": mk.rel(run / "input.png")})
    for k in ("v2_reference", "v2_reference_thick"):
        sources.append({"file": f"guitar7/{k}.png", "source": mk.rel(
            run.parents[3] / "_semantic_cache" / meta["cache_hash"] / f"reference_{meta['reference_key']}.npz")
            + "（edge_mask を元の座標系へ" + ("、3 px に太らせた表示用）" if "thick" in k else "）")})
    sources.append({"file": "guitar7/v2_output_n16.png", "source": mk.rel(run / "final_sketch.png")})
    sources.append({"file": "guitar7/v2_output_n16_1024.png", "source": mk.rel(run / "final_svg.svg")})

    # 原稿の版（D0b）：今のスライドの元の PNG をそのまま並べる
    old = {k: Image.open(OLD / f"{k}.png").convert("RGB") for k in ("input", "reference_thick", "output_n16")}
    for k in old:
        sources.append({"file": f"guitar7_compare.png（原稿の版 {k}）", "source": mk.rel(OLD / f"{k}.png")})
    for k, im in old.items():
        im.save(d / f"d0b_{k}.png")
    rows = [("原稿の版\n(D0b)", [d / "d0b_input.png", d / "d0b_reference_thick.png", d / "d0b_output_n16.png"]),
            ("新しい版\n(V2)", [d / "v2_input.png", d / "v2_reference_thick.png", d / "v2_output_n16.png"])]
    mk.sheet(rows, ["入力", "参照輪郭", "出力（16 本）"], OUT / "guitar7_compare.png", label_w=220)
    parts = [(p["name"], bool(p.get("in_reference")), round(p.get("weight", 1.0), 4)) for p in meta["effective_parts"]]
    return {"run": mk.rel(run), "reference_key": meta["reference_key"], "E_px_opt_frame": int(edge.sum()),
            "effective_parts": parts, "sam_dropped_parts": meta.get("sam_dropped_parts"),
            "candidates_offered": meta.get("candidates_offered"),
            "input_same_as_d0b": bool(np.array_equal(np.asarray(inp), np.asarray(old["input"])))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    summary = {"task1": task1(sources), "task2": task2(sources)}
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
