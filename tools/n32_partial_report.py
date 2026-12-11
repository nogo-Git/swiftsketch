#!/usr/bin/env python3
"""Provisional table of Unseen n = 32 on the images where V2 and ControlSketch are both done (the user's request of
12/11). No GPU: the V2 / ControlSketch runs done so far are rendered and scored on the CPU with the same functions
as the 12/10 report (tools/seen_unseen_report.py: plan items, render_unit, seen_unseen_score_cpu.py, _rows_of_dir);
the SwiftSketch models (all 800 done) come from the 12/10 per_image.csv and the F1cs scores, cut to the same images.
Can be run again whenever more runs are done (the scheduler keeps waiting; nothing of it is touched).

    nice -n 10 /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/n32_partial_report.py

Output (new each time): outputs/seen_unseen_large/report_n32_partial/<stamp>/ (plan, sketches, scores, per_image.csv)
and outputs/seen_unseen_large/report_n32_<k>.md (k = images; an existing name gets _<stamp>)
"""

import csv
import datetime as dt
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import no_lion_report as nl  # noqa: E402
import seen_unseen_report as rp  # noqa: E402

BASE = rp.BASE
METRICS = nl.METRICS
NAMES = nl.NAMES
SWIFT = ["public", "ii500", "iii500", "F1", "F1cs", "A", "C2"]
PAIRS = [("V2", "CS"), ("public", "V2"), ("public", "CS"), ("ii500", "V2"), ("ii500", "CS"), ("iii500", "V2"),
         ("iii500", "CS"), ("F1", "V2"), ("F1", "CS"), ("A", "V2"), ("A", "CS"), ("C2", "V2"), ("C2", "CS"),
         ("F1cs", "V2"), ("F1cs", "CS"), ("F1", "public"), ("F1", "ii500"), ("iii500", "ii500"), ("F1cs", "ii500"),
         ("F1", "F1cs")]


def done_both():
    """{stem: class} of the Unseen images whose T32_s0 and KM32_s0 runs are done, and the done counts"""
    done = {f.parent.name for f in rp.DIST.glob("claims/*32_s0__*/done")}
    rows = [(c, Path(f).stem) for c, f in rp.rows_of(rp.SETS["unseen"]["list"])]
    v2 = {s for c, s in rows if f"T32_s0__{s}" in done}
    cs = {s for c, s in rows if f"KM32_s0__{s}" in done}
    cls = dict((s, c) for c, s in rows)
    return {s: cls[s] for s in v2 & cs}, len(v2), len(cs)


def score(R, both):
    units = {}
    for method, tag in (("V2", "T32_s0"), ("CS", "KM32_s0")):
        items = []
        for stem, c in sorted(both.items(), key=lambda x: (x[1], x[0])):
            p = rp.run_svg(rp.SETS["unseen"]["runs"], tag, 32, c, stem)
            assert p, (tag, stem)
            items.append([c, stem, str(p)])
        units[f"{method}_unseen_n32"] = dict(method=method, set="unseen", n=32, items=items)
    R.mkdir(parents=True, exist_ok=True)
    (R / "plan.json").write_text(json.dumps(dict(cut=str(rp.now()), units=units), indent=0))
    rp.cpuwork(R)   # nice 10, 2 units at a time, 4 threads each (reuses an earlier identical unit if there is one)
    jobs = [(str(R / "opt" / u["method"] / "unseen" / "n32"), "n32_s0_w5", dict(method=u["method"], seed=0, n=32),
             "unseen", None) for u in units.values()]
    rows = rp.collect(jobs, procs=2)
    rp.write_csv(R / "per_image.csv", rows)
    return rows


def r3(v):
    return nl.r3(v)


def table(idx, units, methods, samples, seed=0):
    return nl.mean_table(idx, units, methods, samples, seed)


def main():
    stamp = f"{rp.now():%Y%m%d_%H%M}"
    both, n_v2, n_cs = done_both()
    k = len(both)
    per_cls = Counter(both.values())
    R = BASE / "report_n32_partial" / stamp
    rp.log(f"START {k} images (V2 {n_v2}, CS {n_cs}) -> {R}")
    new_rows = score(R, both)

    idx, src = nl.load()
    # the 12/10 rows of V2 / CS Unseen n = 32 (scored on a GPU) are kept apart for the check; the new rows replace them
    old = {m: dict(idx.pop(("unseen", m, 0, 32), {})) for m in ("V2", "CS")}
    for r in new_rows:
        idx[("unseen", r["method"], 0, 32)][r["sample"]] = {kk: str(v) for kk, v in r.items()}
    # check: the images scored both on 12/10 (GPU) and now (CPU)
    worst, checked = 0.0, 0
    for m in ("V2", "CS"):
        for s, r in old[m].items():
            if s in idx[("unseen", m, 0, 32)]:
                for kk in METRICS:
                    worst = max(worst, abs(float(r[kk]) - float(idx[("unseen", m, 0, 32)][s][kk])))
                    checked += 1

    U = sorted(both)
    for m in ["V2", "CS"] + SWIFT:
        missing = [s for s in U if s not in idx[("unseen", m, 0, 32)]]
        assert not missing, (m, missing[:3])
    S600 = nl.common(idx, [("seen", m, 0, 32) for m in ["V2", "CS"]], nl.SEEN_CLASSES)

    L = [f"# Unseen の n = 32 の暫定の集計（{k} 枚）", "",
         f"**Unseen の n = 32 は {k} 枚（" + ("各クラス " + str(per_cls[nl.UNSEEN_CLASSES[0]]) + " 枚"
                                          if len(set(per_cls.values())) == 1 else "、".join(f"{c} {per_cls[c]}" for c in nl.UNSEEN_CLASSES))
         + "）の暫定の値**", "",
         f"`tools/n32_partial_report.py`（{rp.now():%Y-%m-%d %H:%M}、GPU は使っていない）。出力：`{R.relative_to(rp.REPO)}/`", "",
         "## 出典と選び方", "",
         f"- 対象：Unseen 800 のうち、V2（`v2_unseen/runs/T32_s0`）と ControlSketch（k-means 版、`v2_unseen/runs/KM32_s0`）の"
         f"両方が済んだ {k} 枚（`v2_seen/dist/claims/<key>/done`、{rp.now():%m/%d %H:%M} 時点。V2 {n_v2}/800、ControlSketch {n_cs}/800）",
         "- クラスごとの枚数：" + "、".join(f"{c} {per_cls[c]}" for c in nl.UNSEEN_CLASSES),
         "- V2・ControlSketch：stroke-width 5.0・512 px で描いた PNG を CPU で採点（`tools/seen_unseen_score_cpu.py`、"
         "12/10 の集計と同じ手順・参照で device = cpu。nice 10、4 スレッド）。R_out・R_elem・Top1・Top3 は `tools/seen_unseen_report.py` の関数",
         f"- 確かめ：12/10 の集計で GPU で採点した Unseen n = 32 の画像（V2 {len(old['V2'])} 枚、ControlSketch {len(old['CS'])} 枚）と、"
         f"今回 CPU で採点した値を {checked} 項目比べた：差の最大 {worst:.1e}",
         "- SwiftSketch 系（公開、(ii) 500、(iii) 500、F1、A、C2）：12/10 の集計の値（`outputs/seen_unseen_large/report_20261210_0900/per_image.csv`）"
         f"を同じ {k} 枚に絞った。F1cs：`outputs/cs_f1/per_image_F1cs_cpu_all.csv`（Unseen の n = 32 は乱数 0・1・2 とも"
         f" {src[('unseen', 0, 32)]} で生成した暫定の値、採点は CPU）",
         "- 値は乱数 0（SwiftSketch 系の 3 乱数の平均の表は別に示す）。差は A − B、画像ごとの対応あり。"
         "平均（標準誤差、両側の Wilcoxon の符号順位検定の p）", ""]

    units = [("unseen", 32)]
    samples = {("unseen", 32): U}
    L += [f"## Unseen 800 のうち {k} 枚、n = 32：全手法（Unseen の n = 32 は {k} 枚の暫定の値）", "", "乱数 0：", ""]
    L += table(idx, units, ["V2", "CS"] + SWIFT, samples)
    L += ["", "SwiftSketch 系の 3 乱数の平均（画像ごとに乱数 0・1・2 の平均をとってから画像の平均）：", "",
          "| 手法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for m in SWIFT:
        cells = [r3(st.mean(st.mean(float(idx[("unseen", m, sd, 32)][x][kk]) for sd in (0, 1, 2)) for x in U))
                 for kk in METRICS]
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    L += ["", "差（乱数 0）：", "", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    L += [nl.diff_row(idx, units, a, b, samples) for a, b in PAIRS]
    L += ["", "クラスごと（乱数 0、Recognition と R_elem）：", "",
          "| クラス | 枚数 | " + " | ".join(f"{NAMES[m]} Rec." for m in ["V2", "CS", "ii500", "iii500", "F1", "F1cs"])
          + " | V2 − CS Rec. | V2 − CS R_elem |", "|---|---|" + "---|" * 8]
    for c in nl.UNSEEN_CLASSES:
        xs = [s for s in U if both[s] == c]
        mv = {m: st.mean(float(idx[("unseen", m, 0, 32)][x]["Recognition"]) for x in xs)
              for m in ["V2", "CS", "ii500", "iii500", "F1", "F1cs"]}
        de = st.mean(float(idx[("unseen", "V2", 0, 32)][x]["R_elem"]) - float(idx[("unseen", "CS", 0, 32)][x]["R_elem"])
                     for x in xs)
        L.append(f"| {c} | {len(xs)} | " + " | ".join(r3(mv[m]) for m in mv) + f" | {nl.sgn(mv['V2'] - mv['CS'])} | {nl.sgn(de)} |")
    L.append("")

    # optimization: Seen 600 + Unseen k
    both_units = [("seen", 32), ("unseen", 32)]
    s2 = {("seen", 32): S600, ("unseen", 32): U}
    L += [f"## 最適化どうし、n = 32：Seen 600 ＋ Unseen {k} ＝ {len(S600) + k} 枚（Unseen の n = 32 は {k} 枚の暫定の値）", ""]
    L += table(idx, both_units, ["V2", "CS"], s2)
    L += ["", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
          nl.diff_row(idx, both_units, "V2", "CS", s2), "",
          f"参考：Seen 600 だけ（n = 32）", ""]
    L += table(idx, [("seen", 32)], ["V2", "CS"], {("seen", 32): S600})
    L += ["", "| A − B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
          nl.diff_row(idx, [("seen", 32)], "V2", "CS", {("seen", 32): S600}), ""]

    out = BASE / f"report_n32_{k}.md"
    if out.exists():
        out = out.with_name(f"report_n32_{k}_{stamp}.md")
    out.write_text("\n".join(L) + "\n")
    (R / "report.md").write_text("\n".join(L) + "\n")
    rp.log(f"WROTE {out}")


if __name__ == "__main__":
    main()
