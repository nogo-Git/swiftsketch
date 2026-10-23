#!/usr/bin/env python3
"""定性評価の図に載せる画像の候補を選ぶ。

画像ごとの F4 から「提案手法 − ControlSketch」の差を計算して並べ，
上位の候補（クラスの重複を制限）を表で出力し，同じレイアウトのコンタクトシートを作る。

入力のスコア CSV は縦持ち（1 行 = 1 run）:
    image,method,n,seed,F4
    rabbit_1,ours,16,0,0.612
    rabbit_1,controlsketch,16,0,0.431
    ...
method の値は config の methods[].key に合わせる。列名は config の selection.columns で変更できる。

使い方:
    python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml
    python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml --top 12 --per-class 2
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_qualitative import build_svg, class_of, export  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--per-class", type=int, default=1, help="1 クラスから採る最大枚数")
    ap.add_argument("--rank-n", type=int, default=None, help="この n の差で並べる（既定: n_list の最小）")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sel = cfg["selection"]
    col = {"image": "image", "method": "method", "n": "n", "seed": "seed", "score": "F4"}
    col.update(sel.get("columns", {}))
    a_key, b_key = sel["baseline"], sel["proposed"]
    rank_n = args.rank_n or min(cfg["n_list"])

    # (image, method, n) -> [scores over seeds]
    s: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    with open(sel["scores_csv"], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seeds = sel.get("seeds")
            if seeds is not None and int(row[col["seed"]]) not in seeds:
                continue
            s[(row[col["image"]], row[col["method"]], int(row[col["n"]]))].append(float(row[col["score"]]))

    images = sorted({k[0] for k in s})
    rows = []
    for im in images:
        d = {}
        for n in cfg["n_list"]:
            a, b = s.get((im, a_key, n)), s.get((im, b_key, n))
            if a and b:
                d[n] = (mean(a), mean(b), mean(b) - mean(a))
        if rank_n in d:
            rows.append((im, d))
    rows.sort(key=lambda r: -r[1][rank_n][2])

    hdr = f"{'image':<14}" + "".join(f"  ΔF4(n={n})" for n in cfg["n_list"]) + f"   CS(n={rank_n})  Ours(n={rank_n})"
    print(hdr)
    print("-" * len(hdr))
    for im, d in rows:
        print(f"{im:<14}" + "".join(f"  {d[n][2]:+9.3f}" if n in d else "        —" for n in cfg["n_list"])
              + f"   {d[rank_n][0]:.3f}     {d[rank_n][1]:.3f}")

    picked, per = [], defaultdict(int)
    for im, _ in rows:
        c = class_of(im)
        if per[c] < args.per_class:
            picked.append(im)
            per[c] += 1
        if len(picked) >= args.top:
            break
    print("\n候補（上位，クラス重複を制限）:", " ".join(picked))
    print("※ 図には差の大きさだけでなく，差が目で見て分かるもの・クラスの多様性・失敗例も考慮して選ぶこと")

    if not args.no_sheet:
        out = Path(sel.get("sheet_output", "paper/fig/_qualitative_candidates.pdf"))
        sheet_cfg = dict(cfg, row_labels=True)
        export(build_svg(sheet_cfg, picked), out, 120)


if __name__ == "__main__":
    main()
