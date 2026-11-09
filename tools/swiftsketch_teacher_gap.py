"""Is the lower Recognition of (iii) than (ii) already in the teachers? (no GPU; scores of the final evaluation)

On the 120 images of the comparison with the optimization (outputs/opt_compare/selection.txt),
w5 (lines 5.0 at 512), from outputs/swiftsketch_eval/final/summary/per_image.csv:

    table   per n = 16 / 24 / 32: Recognition, DreamSim (distance, lower is closer), MS-SSIM of
            the teachers' optimization (V2: teacher of (iii); ControlSketch: teacher of (ii),
            seed 0) and of (iii) / (ii) (seed 0 and the mean of the 3 seeds); per image the gap
            of the teachers (V2 - CS), the gap of the students ((iii) - (ii)), their difference
            (student gap - teacher gap: what training adds), what each student keeps of its
            teacher ((iii) - V2, (ii) - CS), mean, SE, Wilcoxon p, and the Pearson r of the two
            gaps over the images -> OUT/table.csv, OUT/gaps.csv, OUT/table.md
    grid    per class 3 images (random.Random(f"{SEED}-grid-{class}").sample of the sorted 20),
            n = 16 / 32, seed 0: input, V2, ControlSketch, (iii), (ii), as the w5 renders of the
            evaluation, embedded in OUT/grid.html (JPEG, 256 px)

OUT = outputs/swiftsketch_eval/teacher_gap. Usage: python tools/swiftsketch_teacher_gap.py [table | grid]
"""

import base64
import csv
import html
import io
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import pearsonr, wilcoxon

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "outputs/swiftsketch_eval"
FINAL = EVAL / "final"
OUT = EVAL / "teacher_gap"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
SEED = 20261109
NS = (16, 24, 32)
METRICS = ("Recognition", "DreamSim", "MS-SSIM")
CLASSES = ("bird", "cat", "dog", "lion", "elephant", "fish")
NAMES = {"V2": "V2（(iii) の教師）", "CS": "ControlSketch（(ii) の教師）", "cond_iii": "(iii)", "cond_ii": "(ii)"}


def selection():
    return [(c, Path(n).stem) for c, n in (line.split() for line in SELECTION.read_text().splitlines() if line.strip())]


def scores():
    """{(method, n, sample): {metric: [seed values]}} for the 120, w5"""
    keep = {s for _, s in selection()}
    out = defaultdict(lambda: defaultdict(list))
    with (FINAL / "summary/per_image.csv").open() as f:
        for r in csv.DictReader(f):
            if r["width"] == "w5" and r["sample"] in keep and r["method"] in NAMES:
                for m in METRICS:
                    out[(r["method"], int(r["n"]), r["sample"])][m].append(float(r[m]))
    return out


def table():
    data = scores()
    samples = [s for _, s in selection()]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, gaps = [], []
    for n in NS:
        get = {(meth, which): {m: np.array([(v[m][0] if which == "s0" else st.mean(v[m]))
                                            for v in (data[(meth, n, s)] for s in samples)]) for m in METRICS}
               for meth in NAMES for which in ("s0", "mean")}
        for meth, which in (("V2", "s0"), ("CS", "s0"), ("cond_iii", "s0"), ("cond_iii", "mean"),
                            ("cond_ii", "s0"), ("cond_ii", "mean")):
            assert all(len(data[(meth, n, s)][METRICS[0]]) == (1 if meth in ("V2", "CS") else 3) for s in samples)
            rows.append({"n": n, "method": NAMES[meth], "seeds": "seed 0" if which == "s0" or meth in ("V2", "CS") else "3 seeds",
                         **{m: get[(meth, which)][m].mean() for m in METRICS}})
        for m in METRICS:
            teacher = get[("V2", "s0")][m] - get[("CS", "s0")][m]
            for which in ("mean", "s0"):
                student = get[("cond_iii", which)][m] - get[("cond_ii", which)][m]
                for what, d in (("teacher gap: V2 - CS", teacher), ("student gap: (iii) - (ii)", student),
                                ("student gap - teacher gap", student - teacher),
                                ("(iii) - V2", get[("cond_iii", which)][m] - get[("V2", "s0")][m]),
                                ("(ii) - CS", get[("cond_ii", which)][m] - get[("CS", "s0")][m])):
                    if which == "s0" and what == "teacher gap: V2 - CS":
                        continue
                    gaps.append({"n": n, "metric": m, "students": "3 seeds" if which == "mean" else "seed 0", "what": what,
                                 "mean": d.mean(), "se": d.std(ddof=1) / len(d) ** 0.5,
                                 "p": wilcoxon(d).pvalue if np.any(d) else 1.0, "images": len(d),
                                 "r_teacher_student": pearsonr(teacher, student)[0] if what.startswith("student gap -") else ""})
    for name, rs in (("table.csv", rows), ("gaps.csv", gaps)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    md = ["# 教師と生徒：Recognition・DreamSim・MS-SSIM（最適化との比較の 120 枚、w5）", "",
          "DreamSim は距離（低いほど入力に近い）。教師は最適化の出力（乱数 0）、生徒は SwiftSketch。", ""]
    for n in NS:
        md += [f"## n = {n}", "", "| 手法 | 乱数 | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        md += [f"| {r['method']} | {r['seeds']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |"
               for r in rows if r["n"] == n]
        md += ["", "差（1 枚ごとの差の平均 ± SE、Wilcoxon p。生徒は乱数 3 つの平均）", "",
               "| 何の差 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        for what in ("teacher gap: V2 - CS", "student gap: (iii) - (ii)", "student gap - teacher gap", "(iii) - V2", "(ii) - CS"):
            cells = []
            for m in METRICS:
                g = next(g for g in gaps if g["n"] == n and g["metric"] == m and g["what"] == what and g["students"] == "3 seeds")
                cells.append(f"{g['mean']:+.3f} ± {g['se']:.3f} (p={g['p']:.1g})")
            md.append(f"| {what} | " + " | ".join(cells) + " |")
        rs = [g for g in gaps if g["n"] == n and g["what"] == "student gap - teacher gap" and g["students"] == "3 seeds"]
        md += ["", "1 枚ごとの教師の差と生徒の差の相関 r: " + "、".join(f"{g['metric']} {g['r_teacher_student']:.2f}" for g in rs), ""]
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def embed(path, size=256):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def grid():
    data = scores()
    by_class = defaultdict(list)
    for c, s in selection():
        by_class[c].append(s)
    cols = [("入力", None), ("V2（(iii) の教師）", "V2"), ("ControlSketch（(ii) の教師）", "CS"), ("(iii)", "cond_iii"), ("(ii)", "cond_ii")]
    paths = {"V2": "opt/V2/{c}/{s}/n{n}_s0_w5.png", "CS": "opt/CS/{c}/{s}/n{n}_s0_w5.png",
             "cond_iii": "gen/cond_iii/heldout/s0/{c}/{s}/n{n}_s0_w5.png", "cond_ii": "gen/cond_ii/heldout/s0/{c}/{s}/n{n}_s0_w5.png"}
    body, picked = [], []
    for c in CLASSES:
        for s in sorted(random.Random(f"{SEED}-grid-{c}").sample(sorted(by_class[c]), 3)):
            picked.append(f"{c} {s}")
            body.append(f'<h2>{c} / {html.escape(s)}</h2><div class="grid">')
            body += [f'<div class="head">{html.escape(t)}</div>' for t, _ in cols]
            for n in (16, 32):
                for title, meth in cols:
                    if meth is None:
                        src, cap = EVAL / f"refs/heldout/{c}/{s}.png", f"n = {n}"
                    else:
                        src = FINAL / paths[meth].format(c=c, s=s, n=n)
                        v = data[(meth, n, s)]
                        cap = f"Rec {v['Recognition'][0]:.2f} · DS {v['DreamSim'][0]:.2f} · MS {v['MS-SSIM'][0]:.2f}"
                    body.append(f'<figure><img src="{embed(src)}" alt="{html.escape(title)} n={n}"><figcaption>{cap}</figcaption></figure>')
            body.append("</div>")
    page = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>(iii) と (ii) の比較</title>
<style>
:root {{ --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --line: #ddddd6; --card: #ffffff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1b1b1a; --fg: #ecece8; --muted: #a3a39c; --line: #3a3a37; --card: #262624; }} }}
body {{ background: var(--bg); color: var(--fg); font: 14px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1400px; padding: 16px; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin: 28px 0 8px; }}
p {{ color: var(--muted); max-width: 70em; }}
.grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }}
.head {{ font-weight: 600; font-size: 13px; }}
figure {{ margin: 0; background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 4px; }}
img {{ width: 100%; height: auto; display: block; background: #fff; }}
figcaption {{ font-size: 11px; color: var(--muted); text-align: center; font-variant-numeric: tabular-nums; }}
</style></head><body>
<h1>(iii) と (ii)：同じ入力での出力（最適化との比較の 120 枚から各クラス 3 枚、乱数 0）</h1>
<p>行は n = 16（上）と n = 32（下）。列は入力・V2（(iii) の教師データを作った最適化）・ControlSketch（(ii) の教師）・(iii)・(ii)。
教師の列は、この評価画像に最適化をかけた出力で、学習に使った教師そのものではない。線はすべて評価と同じ太さ 5.0（512 px）での描画。
入力は採点の参照画像。数値は Recognition（高いほどよい）・DreamSim（距離、低いほどよい）・MS-SSIM。画像の選び方：random.Random("{SEED}-grid-クラス").sample(各クラス 20 枚, 3)。</p>
{''.join(body)}
</body></html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grid.html").write_text(page)
    (OUT / "grid_images.txt").write_text("\n".join(picked) + "\n")
    print(f"{len(picked)} images -> {OUT / 'grid.html'} ({len(page) / 1e6:.1f} MB)")
    return 0


def main():
    cmds = sys.argv[1:] or ["table", "grid"]
    if not set(cmds) <= {"table", "grid"}:
        raise SystemExit(__doc__)
    for cmd in cmds:
        {"table": table, "grid": grid}[cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
