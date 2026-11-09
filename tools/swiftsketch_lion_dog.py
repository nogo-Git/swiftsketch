"""Why lion sketches of (iii) come out as dog: grids of the same inputs and the recall of the mane (no GPU).

Hold-out lions (outputs/opt_compare/inputs/lion, 100), w5 renders of the final evaluation
(outputs/swiftsketch_eval/final), CLIP probabilities of tools/swiftsketch_recognition_full.py.
The hold-out images have ControlSketch's teacher sketch (svg_16s / 32s of the npz) but V2's
only for the 20 lions of the comparison with the optimization (outputs/opt_compare/selection.txt).

    render   ControlSketch's svg_16s / 24s / 32s of the 100 lions as the evaluation draws them
             (512 canvas, stroke-width 5.0, cairosvg, white) -> OUT/cs/<sample>/n<n>_s0_w5.png,
             and their 300 class probabilities on the CPU (the scorer of
             tools/swiftsketch_recognition_full.py) -> OUT/cs_probs.npz
    grid     OUT/grid_heldout.html: of the 100, 10 whose (iii) seed 0 sketch has dog first at both
             n = 16 and 32 (random.Random(f"{SEED}-dog").sample of the sorted list) and 5 with lion
             first at both (f"{SEED}-lion"); columns input, ControlSketch (teacher), (iii), (ii)
             (no V2: it has no V2 sketch for most of them); n = 16 / 32, seed 0.
             OUT/grid_opt120.html: all 20 lions of the comparison, with V2; ordered by the class
             that came first for (iii) at n = 16 / 32. Every sketch with p(lion), p(dog) and the
             class that came first; images embedded (JPEG, 256 px)
    mane     recall at 4 px of the element contours of the hold-out reference (as R_elem of
             tools/swiftsketch_final_summary.py, HeldoutReference: SAM3 masks of the V2 table,
             contour minus the pixels within 4 px of the outline, >= 30 px) of the lions, per
             element, for (iii), (ii) (3 seeds, mean per image), ControlSketch's teacher (100) and
             V2 (20); (iii) - (ii) per image: mean, SE, Wilcoxon p -> OUT/elements.csv, mane.md

OUT = outputs/swiftsketch_eval/lion_dog. Run with mysketch_env_qwen (CLIP, cairosvg, scipy).
Usage: OMP_NUM_THREADS=8 python tools/swiftsketch_lion_dog.py render | grid | mane
"""

import base64
import csv
import html
import io
import json
import random
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import swiftsketch_recognition_full as rf  # noqa: E402

EVAL = REPO / "outputs/swiftsketch_eval"
FINAL = EVAL / "final"
OUT = EVAL / "lion_dog"
INPUTS = REPO / "outputs/opt_compare/inputs/lion"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
SEED = 20261109
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
CLASSES = json.loads((rf.OUT / "classes.json").read_text())
LION, DOG = CLASSES.index("lion"), CLASSES.index("dog")


def lions():
    return sorted(p.stem for p in INPUTS.glob("*.npz"))


def opt120():
    return sorted(Path(line.split()[1]).stem for line in SELECTION.read_text().splitlines() if line.startswith("lion "))


def render():
    import cairosvg

    rows = []
    for sample in lions():
        with np.load(INPUTS / f"{sample}.npz", allow_pickle=True) as d:
            texts = {n: str(d[f"svg_{n}s"]) for n in NS}
        for n, text in texts.items():
            if 'width="512"' not in text or not re.search(r'stroke-width="5\.0"', text):
                raise SystemExit(f"{sample} n={n}: not a 512 canvas with stroke-width 5.0")
            png = OUT / "cs" / sample / f"n{n}_s0_w5.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            png.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                             background_color="white"))
            rows.append((sample, n, png))
    s = rf.scorer()
    prob = np.stack([rf.probabilities(s, str(p)) for _, _, p in rows]).astype(np.float32)
    np.savez_compressed(OUT / "cs_probs.npz", sample=[r[0] for r in rows], n=[r[1] for r in rows], prob=prob)
    # the 20 rendered by the evaluation too: the same probabilities?
    z = np.load(rf.OUT / "probs" / "CS_s0_n16.npz")
    saved = dict(zip(z["sample"], z["prob"]))
    diff = max(float(np.abs(p - saved[r[0]]).max()) for r, p in zip(rows, prob) if r[1] == 16 and r[0] in saved)
    print(f"{len(rows)} renders; the 20 of the evaluation, n=16: max |diff| of the probabilities {diff:.1e}")
    return 0


def probs():
    """{(method, n, sample): probability vector}, seed 0"""
    out = {}
    for m in ("cond_iii", "cond_ii", "V2"):
        for n in NS:
            z = np.load(rf.OUT / "probs" / f"{m}_s0_n{n}.npz")
            out.update({(m, n, s): p for s, c, p in zip(z["sample"], z["cls"], z["prob"]) if c == "lion"})
    z = np.load(OUT / "cs_probs.npz")
    out.update({("CS", int(n), s): p for s, n, p in zip(z["sample"], z["n"], z["prob"])})
    return out


def embed(path, size=256):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def page(title, intro, sections):
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --line: #ddddd6; --card: #ffffff; --dog: #b0451f; --lion: #2f6f3e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1b1b1a; --fg: #ecece8; --muted: #a3a39c; --line: #3a3a37; --card: #262624; --dog: #f08a63; --lion: #7fc890; }} }}
body {{ background: var(--bg); color: var(--fg); font: 14px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1400px; padding: 16px; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin: 28px 0 8px; }} h3 {{ font-size: 14px; margin: 18px 0 6px; }}
p {{ color: var(--muted); max-width: 72em; }}
.grid {{ display: grid; gap: 8px; }}
.head {{ font-weight: 600; font-size: 13px; }}
figure {{ margin: 0; background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 4px; }}
img {{ width: 100%; height: auto; display: block; background: #fff; }}
figcaption {{ font-size: 11px; color: var(--muted); text-align: center; font-variant-numeric: tabular-nums; }}
.dog {{ color: var(--dog); font-weight: 600; }} .lion {{ color: var(--lion); font-weight: 600; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
{intro}
{''.join(sections)}
</body></html>
"""


def caption(p):
    first = CLASSES[int(p.argmax())]
    cls = "dog" if first == "dog" else ("lion" if first == "lion" else "")
    return (f"lion {p[LION]:.2f} · dog {p[DOG]:.2f}<br>1 位 <span class=\"{cls}\">{html.escape(first)}</span>")


def block(sample, cols, pr, note=""):
    paths = {"V2": FINAL / f"opt/V2/lion/{sample}/n{{n}}_s0_w5.png", "CS": OUT / f"cs/{sample}/n{{n}}_s0_w5.png",
             "cond_iii": FINAL / f"gen/cond_iii/heldout/s0/lion/{sample}/n{{n}}_s0_w5.png",
             "cond_ii": FINAL / f"gen/cond_ii/heldout/s0/lion/{sample}/n{{n}}_s0_w5.png"}
    out = [f'<h3>{html.escape(sample)}{note}</h3><div class="grid" style="grid-template-columns: repeat({len(cols)}, minmax(0, 1fr))">']
    out += [f'<div class="head">{html.escape(t)}</div>' for t, _ in cols]
    for n in (16, 32):
        for title, m in cols:
            if m is None:
                out.append(f'<figure><img src="{embed(EVAL / f"refs/heldout/lion/{sample}.png")}" alt="入力"><figcaption>n = {n}</figcaption></figure>')
            else:
                out.append(f'<figure><img src="{embed(str(paths[m]).format(n=n))}" alt="{html.escape(title)} n={n}">'
                           f'<figcaption>{caption(pr[(m, n, sample)])}</figcaption></figure>')
    return "".join(out) + "</div>"


def grid():
    pr = probs()
    first = lambda m, n, s: CLASSES[int(pr[(m, n, s)].argmax())]  # noqa: E731
    dog = [s for s in lions() if first("cond_iii", 16, s) == "dog" and first("cond_iii", 32, s) == "dog"]
    lion = [s for s in lions() if first("cond_iii", 16, s) == "lion" and first("cond_iii", 32, s) == "lion"]
    pick_dog = sorted(random.Random(f"{SEED}-dog").sample(dog, 10))
    pick_lion = sorted(random.Random(f"{SEED}-lion").sample(lion, 5))
    common = ("<p>線はすべて評価と同じ太さ 5.0（512 px）での描画、乱数 0。各画像の下は CLIP（300 クラス）の lion・dog の確率と 1 位のクラス。"
              "ControlSketch（教師）は入力の npz に入っている元の ControlSketch のスケッチ（学習の教師データと同じ作り方）。"
              "V2（教師）は最適化との比較で V2 をこの評価画像にかけたもの。入力は採点の参照画像。</p>")
    cols = [("入力", None), ("ControlSketch（教師）", "CS"), ("(iii)", "cond_iii"), ("(ii)", "cond_ii")]
    intro = (f"<p>取り分けの lion 100 枚のうち、(iii)（乱数 0）で n = 16・32 の両方とも dog が 1 位になったもの {len(dog)} 枚から 10 枚、"
             f"両方とも lion が 1 位になったもの {len(lion)} 枚から 5 枚（random.Random(\"{SEED}-dog\" / \"{SEED}-lion\").sample）。"
             "取り分けの大半には V2 の教師の出力がないため、V2 の列は省いた（120 枚に含まれる 20 枚は grid_opt120.html）。</p>" + common)
    sections = ["<h2>(iii) で dog が 1 位（10 枚）</h2>"] + [block(s, cols, pr) for s in pick_dog]
    sections += ["<h2>(iii) で lion が 1 位（5 枚）</h2>"] + [block(s, cols, pr) for s in pick_lion]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grid_heldout.html").write_text(page("lion：(iii) で dog になるもの・ならないもの", intro, sections))
    cols = [("入力", None), ("V2（教師）", "V2"), ("ControlSketch（教師）", "CS"), ("(iii)", "cond_iii"), ("(ii)", "cond_ii")]
    groups = {}
    for s in opt120():
        groups.setdefault((first("cond_iii", 16, s), first("cond_iii", 32, s)), []).append(s)
    order = sorted(groups, key=lambda k: (-(k == ("dog", "dog")), -(k == ("lion", "lion")), k))
    sections = []
    for k in order:
        sections.append(f"<h2>(iii) の 1 位：n=16 {html.escape(k[0])}・n=32 {html.escape(k[1])}（{len(groups[k])} 枚）</h2>")
        sections += [block(s, cols, pr) for s in groups[k]]
    intro = "<p>最適化との比較の 120 枚に含まれる lion 20 枚すべて。(iii)（乱数 0）で n = 16・32 に 1 位になったクラスの組ごとに並べた。</p>" + common
    (OUT / "grid_opt120.html").write_text(page("lion：最適化との比較の 20 枚（V2 の教師つき）", intro, sections))
    (OUT / "grid_images.txt").write_text("".join(f"dog {s}\n" for s in pick_dog) + "".join(f"lion {s}\n" for s in pick_lion))
    for name in ("grid_heldout.html", "grid_opt120.html"):
        print(f"{OUT / name} ({(OUT / name).stat().st_size / 1e6:.1f} MB)")
    print(f"dog at both n: {len(dog)}, lion at both n: {len(lion)}")
    return 0


def recall(path, contours):
    from measure_edge_prf import INK_THRESHOLD, load_ink

    ink = load_ink(Path(path), INK_THRESHOLD, True)
    near = distance_transform_edt(~ink) <= 4.0
    return {name: float((c & near).sum() / c.sum()) for name, c in contours.items()}


def mane():
    import swiftsketch_final_summary as summary

    ref = summary.HeldoutReference()
    rows = []
    for sample in lions():
        _, contours = ref("lion", sample)
        for n in NS:
            for m in ("cond_iii", "cond_ii"):
                for s in SEEDS:
                    for e, r in recall(FINAL / f"gen/{m}/heldout/s{s}/lion/{sample}/n{n}_s{s}_w5.png", contours).items():
                        rows.append({"method": m, "seed": s, "n": n, "sample": sample, "element": e, "recall": r})
            for e, r in recall(OUT / f"cs/{sample}/n{n}_s0_w5.png", contours).items():
                rows.append({"method": "CS", "seed": 0, "n": n, "sample": sample, "element": e, "recall": r})
            if sample in opt120():
                for e, r in recall(FINAL / f"opt/V2/lion/{sample}/n{n}_s0_w5.png", contours).items():
                    rows.append({"method": "V2", "seed": 0, "n": n, "sample": sample, "element": e, "recall": r})
    with (OUT / "elements.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def per_image(m, n, e, keep=None):
        vals = {}
        for r in rows:
            if r["method"] == m and r["n"] == n and r["element"] == e and (keep is None or r["sample"] in keep):
                vals.setdefault(r["sample"], []).append(r["recall"])
        return {k: st.mean(v) for k, v in vals.items()}

    elements = sorted({r["element"] for r in rows}, key=lambda e: (e != "mane", e))
    md = ["# lion の構成要素の再現率（4 px、w5）", "",
          "参照は最終評価の R_elem と同じ（V2 の表の SAM3 マスクの輪郭から外形の 4 px 以内を除いたもの、30 px 以上）。"
          "(iii)・(ii) は乱数 3 つの平均を 1 枚ごとにとってから平均。ControlSketch（教師）は npz の元のスケッチ（100 枚）、V2（教師）は 120 枚に含まれる 20 枚。", ""]
    for keep, title in ((None, "取り分けの lion 100 枚"), (set(opt120()), "最適化との比較の lion 20 枚（V2 あり）")):
        md += [f"## {title}", "", "| 要素 | n | 枚数 | (iii) | (ii) | (iii) − (ii) ± SE | Wilcoxon p | ControlSketch（教師） |"
               + (" V2（教師） |" if keep else ""), "|---|---|---|---|---|---|---|---|" + ("---|" if keep else "")]
        for e in elements:
            for n in NS:
                a, b = per_image("cond_iii", n, e, keep), per_image("cond_ii", n, e, keep)
                both = sorted(set(a) & set(b))
                if not both:
                    continue
                d = np.array([a[k] - b[k] for k in both])
                p = wilcoxon(d).pvalue if np.any(d) else 1.0
                cs = per_image("CS", n, e, keep)
                line = (f"| {e} | {n} | {len(both)} | {st.mean(a[k] for k in both):.3f} | {st.mean(b[k] for k in both):.3f} | "
                        f"{d.mean():+.3f} ± {d.std(ddof=1) / len(d) ** 0.5:.3f} | {p:.2g} | {st.mean(cs[k] for k in both):.3f} |")
                if keep:
                    v2 = per_image("V2", n, e, keep)
                    line += f" {st.mean(v2[k] for k in both):.3f} |"
                md.append(line)
        md.append("")
    (OUT / "mane.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    cmds = sys.argv[1:]
    if not cmds or not set(cmds) <= {"render", "grid", "mane"}:
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    for cmd in cmds:
        {"render": render, "grid": grid, "mane": mane}[cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
