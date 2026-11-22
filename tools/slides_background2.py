"""研究会のスライドの「研究背景 (2/2)」の本数を変えた例で、ゾウの代わりをほかのクラスから探す（GPU なし、既存の出力だけ）。

元：outputs/main_v2 の V2（V2_n<n>_s<seed>_eval_inputs の run の final_svg.svg）、seed 0〜2、n = 32, 24, 16。
対象：評価画像 50 枚のうち airplane, bicycle, fish, flower, horse, house, rabbit, teapot の 40 枚から、
ほかのスライドで使っている teapot_0, airplane_3, rabbit_5, fish_10, flower_5, airplane_0 を除いた画像 × seed 0〜2。

基準（画像を見る前に決めた。機械的に絞る）
    1. n = 32, 24, 16 のすべてで絡まり（11/5 の turn 版 (a')_turn）が 0 本
    2. 1 を満たす組を n = 16 の F4（主表の edge_prf、sigma 4）の高い順に
    3. クラスが重ならないように上位 6 組（1 クラス 1 組なので、同じ画像の別の seed は入らない）

出力（outputs/slides_kenkyukai/background2/）
    all_rows.csv, candidates.csv, candidates_sheet.png（1 行 = 1 組、列 = 入力 / 32 / 24 / 16）、
    overview_<class>.png（1 を満たす全組、クラスごと）、overview/<class>/ と candidates/ に
    <画像>_s<seed>_in.png、<画像>_s<seed>_v2_n<n>.{png,svg}（前回の作業 1 と同じ形式）、
    sources.json, summary.json, README.md, background2.zip

Usage: python tools/slides_background2.py
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402
from slides_background import MAIN, NS, SAMPLES, SEEDS, eval_rows, f4_of, md5, write_csv  # noqa: E402
from slides_candidates_example import a_turn_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai/background2"
CLASSES = ("airplane", "bicycle", "fish", "flower", "horse", "house", "rabbit", "teapot")
USED = {"teapot_0", "airplane_3", "rabbit_5", "fish_10", "flower_5", "airplane_0"}
TOP = 6
HEADERS = ["入力", "32 本", "24 本", "16 本"]


def render(d, stem, runs_n, sources=None, prefix=""):
    mk.input_png(runs_n[16] / "input.png", d / f"{stem}_in.png")
    if sources is not None:
        sources.append({"file": f"{prefix}{stem}_in.png", "source": mk.rel(runs_n[16] / "input.png")})
    for n in NS:
        svg = runs_n[n] / "final_svg.svg"
        mk.svg_png(svg.read_text(), d / f"{stem}_v2_n{n}.png", d / f"{stem}_v2_n{n}.svg", f"{stem} n{n}")
        if sources is not None:
            sources.append({"file": f"{prefix}{stem}_v2_n{n}.png", "source": mk.rel(svg)})
    return [d / f"{stem}_in.png"] + [d / f"{stem}_v2_n{n}.png" for n in NS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = {(n, s): eval_rows(n, s) for n in NS for s in SEEDS}
    f4 = {(n, s): f4_of(n, s) for n in NS for s in SEEDS}
    rows, runs = [], {}
    images = sorted((k for k, r in ev[(16, 0)].items() if r["class_name"] in CLASSES and k not in USED),
                    key=lambda x: (x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1])))
    if len(images) != 40 - len(USED):
        raise SystemExit(f"{len(images)} images")
    for i in images:
        c = ev[(16, 0)][i]["class_name"]
        fg = np.load(SAMPLES / c / f"{i}.npz", allow_pickle=True)["mask"]
        for s in SEEDS:
            row = {"image": i, "class": c, "seed": s}
            for n in NS:
                run = Path(ev[(n, s)][i]["sketch_image"]).parent
                runs[(i, s, n)] = run
                a_turn, a_r2, strokes = a_turn_of(run, MAIN / "runs/_semantic_cache", fg)
                if strokes != n:
                    raise SystemExit(f"{run}: {strokes} strokes")
                row.update({f"a_turn_n{n}": a_turn, f"a_r2_n{n}": a_r2, f"F4_n{n}": round(f4[(n, s)][i], 4)})
            if len({md5(runs[(i, s, n)] / "input.png") for n in NS}) != 1:
                raise SystemExit(f"{i} s{s}: input.png differs between n")
            row["turn0_all"] = int(all(row[f"a_turn_n{n}"] == 0 for n in NS))
            rows.append(row)
    ranked = sorted((r for r in rows if r["turn0_all"]), key=lambda r: (-r["F4_n16"], r["image"], r["seed"]))
    picks, seen = [], set()
    for r in ranked:
        if r["class"] not in seen and len(picks) < TOP:
            picks.append(r)
            seen.add(r["class"])
    for r in rows:
        r["picked"] = int(r in picks)
        r["rank"] = picks.index(r) + 1 if r in picks else ""
    write_csv(OUT / "all_rows.csv", rows)
    write_csv(OUT / "candidates.csv", picks)

    # 1 を満たす全組の一覧（クラスごと、F4 の高い順）
    for c in CLASSES:
        d = OUT / "overview" / c
        d.mkdir(parents=True, exist_ok=True)
        sheet_rows = []
        for r in (r for r in ranked if r["class"] == c):
            i, s = r["image"], r["seed"]
            paths = render(d, f"{i}_s{s}", {n: runs[(i, s, n)] for n in NS})
            sheet_rows.append((f"{i}\nseed {s}\nF4(16) {r['F4_n16']:.3f}" + (f"\n候補 {r['rank']}" if r["picked"] else ""),
                               paths))
        if sheet_rows:
            mk.sheet(sheet_rows, HEADERS, OUT / f"overview_{c}.png", label_w=300)

    d = OUT / "candidates"
    d.mkdir(parents=True, exist_ok=True)
    sources, cand_rows = [], []
    for r in picks:
        i, s = r["image"], r["seed"]
        paths = render(d, f"{i}_s{s}", {n: runs[(i, s, n)] for n in NS}, sources, "candidates/")
        cand_rows.append((f"{r['rank']}. {r['class']}\n{i}\nseed {s}\nF4(16) {r['F4_n16']:.3f}", paths))
    mk.sheet(cand_rows, HEADERS, OUT / "candidates_sheet.png", label_w=300)
    summary = {"images": len(images), "pairs": len(rows),
               "turn0_all_by_class": {c: sum(r["turn0_all"] for r in rows if r["class"] == c) for c in CLASSES},
               "picked": [f"{r['image']} s{r['seed']} F4 {r['F4_n16']}" for r in picks]}
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
