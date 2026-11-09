"""Recall of each element, (iii) vs (ii) and their teachers, on all 6 classes (no GPU).

The element contours of the hold-out reference of the final evaluation (as R_elem of
tools/swiftsketch_final_summary.py, HeldoutReference: SAM3 masks of the V2 table mapped to
the original frame, contour minus the pixels within 4 px of the outline, >= 30 px), recall at
4 px of the w5 sketches (stroke-width 5.0 at 512; outputs/swiftsketch_eval/final).

    compute  per (image, element): contour pixels, the recall of (iii) and (ii) (3 seeds),
             of V2 and ControlSketch (seed 0, the 120 of the comparison) -> OUT/recall.csv
    report   OUT/report.md, heldout.csv, opt120.csv, scatter.png:
             1. the 600: per (class, element, n) (iii), (ii), (iii) - (ii) per image (mean of
                the seeds) +- SE, Wilcoxon p; (class, element) ordered by the mean |difference|
                over n
             2. the 120: with V2 and ControlSketch; the drops teacher -> student
                ((iii) - V2, (ii) - CS) and their difference per image +- SE, Wilcoxon p; the
                elements where (iii) drops more (difference < 0, p < 0.05 at some n)
             3. element size (mean contour pixels over the images of the class) against
                (iii) - (ii), per n, Spearman r

OUT = outputs/swiftsketch_eval/element_recall.
Usage: python tools/swiftsketch_element_recall.py compute | report
"""

import csv
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

EVAL = REPO / "outputs/swiftsketch_eval"
FINAL = EVAL / "final"
OUT = EVAL / "element_recall"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")  # dataviz categorical slots 1-6
SIGMA = 4.0


def heldout():
    """[(class, sample)] of the 600 (final/lists)"""
    rows = [line.split() for line in (FINAL / "lists/heldout.txt").read_text().splitlines() if line.strip()]
    return [(c, Path(f).stem) for c, f in rows]


def opt120():
    return {Path(line.split()[1]).stem for line in SELECTION.read_text().splitlines() if line.strip()}


def one(item):
    from measure_edge_prf import INK_THRESHOLD, load_ink
    import swiftsketch_final_summary as summary

    cls, sample, in120 = item
    _, contours = summary.HeldoutReference()(cls, sample)
    sketches = [(m, s, n, FINAL / f"gen/{m}/heldout/s{s}/{cls}/{sample}/n{n}_s{s}_w5.png")
                for m in ("cond_iii", "cond_ii") for s in SEEDS for n in NS]
    if in120:
        sketches += [(m, 0, n, FINAL / f"opt/{m}/{cls}/{sample}/n{n}_s0_w5.png") for m in ("V2", "CS") for n in NS]
    rows = []
    for m, s, n, path in sketches:
        near = distance_transform_edt(~load_ink(path, INK_THRESHOLD, True)) <= SIGMA
        for e, c in contours.items():
            rows.append({"class": cls, "sample": sample, "element": e, "pixels": int(c.sum()), "method": m, "seed": s,
                         "n": n, "recall": float((c & near).sum() / c.sum())})
    return rows


def compute():
    keep = opt120()
    items = [(c, s, s in keep) for c, s in heldout()]
    assert len(items) == 600 and sum(i[2] for i in items) == 120
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool, (OUT / "recall.csv").open("w", newline="") as f:
        w = None
        for rows in pool.map(one, items, chunksize=4):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
    print(f"{OUT / 'recall.csv'}")
    return 0


def p_of(d):
    return float(wilcoxon(d).pvalue) if np.any(d) else 1.0


def report():
    data = defaultdict(list)  # (method, n, class, element, sample) -> recalls
    pixels = {}
    with (OUT / "recall.csv").open() as f:
        for r in csv.DictReader(f):
            data[(r["method"], int(r["n"]), r["class"], r["element"], r["sample"])].append(float(r["recall"]))
            pixels[(r["class"], r["element"], r["sample"])] = int(r["pixels"])
    keep = opt120()
    elements = sorted({(c, e) for c, e, _ in pixels}, key=lambda k: (CLASSES.index(k[0]), k[1]))

    def values(m, n, c, e, samples):
        return np.array([st.mean(data[(m, n, c, e, s)]) for s in samples])

    rows1, rows2 = [], []
    for c, e in elements:
        samples = sorted(s for cc, ee, s in pixels if (cc, ee) == (c, e))
        in120 = [s for s in samples if s in keep]
        size = st.mean(pixels[(c, e, s)] for s in samples)
        for n in NS:
            a, b = values("cond_iii", n, c, e, samples), values("cond_ii", n, c, e, samples)
            d = a - b
            rows1.append({"class": c, "element": e, "n": n, "images": len(samples), "pixels": size, "iii": a.mean(), "ii": b.mean(),
                          "diff": d.mean(), "se": d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan"), "p": p_of(d)})
            if in120:
                a, b = values("cond_iii", n, c, e, in120), values("cond_ii", n, c, e, in120)
                v2, cs = values("V2", n, c, e, in120), values("CS", n, c, e, in120)
                dd = (a - v2) - (b - cs)
                rows2.append({"class": c, "element": e, "n": n, "images": len(in120), "V2": v2.mean(), "iii": a.mean(),
                              "CS": cs.mean(), "ii": b.mean(), "drop_iii": (a - v2).mean(), "drop_ii": (b - cs).mean(),
                              "diff": dd.mean(), "se": dd.std(ddof=1) / len(dd) ** 0.5 if len(dd) > 1 else float("nan"),
                              "p": p_of(dd), "student_diff": (a - b).mean(), "teacher_diff": (v2 - cs).mean()})
    for name, rows in (("heldout.csv", rows1), ("opt120.csv", rows2)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    tests = len(rows1)
    md = ["# 構成要素ごとの再現率：(iii) と (ii)、教師（4 px、太さ 5.0）", "",
          "参照は最終評価の R_elem と同じ（V2 の表の SAM3 マスクの輪郭から外形の 4 px 以内を除いたもの、30 px 以上）。"
          "生徒は 1 枚ごとに乱数 3 つの平均をとり、差は 1 枚ごとの差の平均 ± SE、p は Wilcoxon。"
          f"検定は 1 の表だけで {tests} 個あるので、目安として Bonferroni の 0.05/{tests} = {0.05 / tests:.1e} 未満に ** を付けた（0.05 未満は *）。", ""]
    star = lambda p: "**" if p < 0.05 / tests else ("*" if p < 0.05 else "")  # noqa: E731
    by = defaultdict(dict)
    for r in rows1:
        by[(r["class"], r["element"])][r["n"]] = r
    order = sorted(by, key=lambda k: -abs(st.mean(by[k][n]["diff"] for n in NS)))
    md += ["## 1. 取り分け 600 枚（差の絶対値の大きい順、n 3 通りの平均で並べた）", "",
           "| クラス | 要素 | 枚数 | 輪郭の画素 | " + " | ".join(f"n={n} (iii) / (ii) | n={n} 差 (p)" for n in NS) + " |",
           "|---|---|---|---|" + "---|---|" * len(NS)]
    for k in order:
        r0 = by[k][16]
        cells = []
        for n in NS:
            r = by[k][n]
            cells += [f"{r['iii']:.3f} / {r['ii']:.3f}", f"{r['diff']:+.3f}{star(r['p'])} ({r['p']:.1g})"]
        md.append(f"| {k[0]} | {k[1]} | {r0['images']} | {r0['pixels']:.0f} | " + " | ".join(cells) + " |")
    neg = [k for k in order if any(by[k][n]["diff"] < 0 and by[k][n]["p"] < 0.05 / tests for n in NS)]
    pos = [k for k in order if any(by[k][n]["diff"] > 0 and by[k][n]["p"] < 0.05 / tests for n in NS)]
    md += ["", f"Bonferroni の水準で (iii) が低い要素（どれかの n）：{', '.join(f'{c}/{e}' for c, e in neg) or 'なし'}",
           f"Bonferroni の水準で (iii) が高い要素（どれかの n）：{', '.join(f'{c}/{e}' for c, e in pos) or 'なし'}", ""]

    by2 = defaultdict(dict)
    for r in rows2:
        by2[(r["class"], r["element"])][r["n"]] = r
    order2 = sorted(by2, key=lambda k: st.mean(by2[k][n]["diff"] for n in NS))
    md += ["## 2. 最適化との比較の 120 枚：教師 → 生徒の落ち幅", "",
           "落ち幅 = 生徒 − 教師（V2 → (iii)、ControlSketch → (ii)）。差 = (V2 → (iii)) − (ControlSketch → (ii))、負なら (iii) の落ち幅のほうが大きい。"
           "差の n 3 通りの平均の小さい順（(iii) の落ち幅が大きい順）。各クラス 20 枚のうち要素のある枚数で計算。", "",
           "| クラス | 要素 | 枚数 | n | V2 | (iii) | ControlSketch | (ii) | V2 → (iii) | CS → (ii) | 差 ± SE | p |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in order2:
        for n in NS:
            r = by2[k][n]
            md.append(f"| {k[0]} | {k[1]} | {r['images']} | {n} | {r['V2']:.3f} | {r['iii']:.3f} | {r['CS']:.3f} | {r['ii']:.3f} | "
                      f"{r['drop_iii']:+.3f} | {r['drop_ii']:+.3f} | {r['diff']:+.3f} ± {r['se']:.3f} | {r['p']:.2g} |")
    md += ["", "まとめ（要素のある画像が 5 枚以上の（クラス, 要素）の平均）：", "",
           "| n | 組の数 | V2 | ControlSketch | (iii) | (ii) | 教師の差 V2 − CS | 生徒の差 (iii) − (ii) | (iii) の落ち幅が大きい組 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for n in NS:
        rs = [by2[k][n] for k in by2 if by2[k][n]["images"] >= 5]
        md.append(f"| {n} | {len(rs)} | " + " | ".join(f"{st.mean(r[x] for r in rs):.3f}" for x in ("V2", "CS", "iii", "ii")) +
                  f" | {st.mean(r['teacher_diff'] for r in rs):+.3f} | {st.mean(r['student_diff'] for r in rs):+.3f} | "
                  f"{sum(r['diff'] < 0 for r in rs)} / {len(rs)} |")
    worse = [k for k in order2 if any(by2[k][n]["diff"] < 0 and by2[k][n]["p"] < 0.05 for n in NS)]
    md += ["", "(iii) の落ち幅のほうが大きい要素（差 < 0 で p < 0.05 の n があるもの、多重比較の補正なし）：",
           ", ".join(f"{c}/{e}（" + "、".join(f"n{n} {by2[(c, e)][n]['diff']:+.3f}, p={by2[(c, e)][n]['p']:.2g}" for n in NS
                                         if by2[(c, e)][n]["diff"] < 0 and by2[(c, e)][n]["p"] < 0.05) + "）" for c, e in worse) or "なし", ""]

    # 3. scatter
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    for family in ("Noto Sans CJK JP", "IPAexGothic", "TakaoGothic"):
        from matplotlib import font_manager
        if any(f.name == family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = family
            break
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, facecolor="#fcfcfb")
    md += ["## 3. 要素の大きさと (iii) − (ii)", "", "要素の大きさ = そのクラスの画像での輪郭の画素数の平均（外形の 4 px 以内を除いた後）。1 点 = 1 つの（クラス, 要素）。", "",
           "| n | Spearman r | p | 点の数 |", "|---|---|---|---|"]
    for ax, n in zip(axes, NS):
        ax.set_facecolor("#fcfcfb")
        rs = [r for r in rows1 if r["n"] == n]
        x = np.array([r["pixels"] for r in rs])
        y = np.array([r["diff"] for r in rs])
        rho, p = spearmanr(x, y)
        md.append(f"| {n} | {rho:+.2f} | {p:.2g} | {len(rs)} |")
        ax.axhline(0, color="#52514e", lw=1, zorder=1)
        ax.grid(True, color="#e6e5e0", lw=0.8, zorder=0)
        for c, color in zip(CLASSES, COLORS):
            sel = [i for i, r in enumerate(rs) if r["class"] == c]
            ax.scatter(x[sel], y[sel], s=42, color=color, edgecolor="#fcfcfb", linewidth=1.2, label=c, zorder=3)
        for i, r in enumerate(rs):
            if abs(r["diff"]) >= 0.05:
                ax.annotate(f"{r['class']}/{r['element']}", (x[i], y[i]), xytext=(4, 3), textcoords="offset points",
                            fontsize=8, color="#52514e")
        ax.set_xscale("log")
        ax.set_title(f"n = {n}（Spearman r = {rho:+.2f}, p = {p:.2g}）", fontsize=11, color="#0b0b0b")
        ax.set_xlabel("要素の輪郭の画素数（平均、対数）")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("再現率の差 (iii) − (ii)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(CLASSES))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "scatter.png", dpi=150, facecolor=fig.get_facecolor())
    md += ["", "図：scatter.png（|差| ≥ 0.05 の点に名前）", ""]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    cmds = sys.argv[1:]
    if not cmds or not set(cmds) <= {"compute", "report"}:
        raise SystemExit(__doc__)
    for cmd in cmds:
        {"compute": compute, "report": report}[cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
