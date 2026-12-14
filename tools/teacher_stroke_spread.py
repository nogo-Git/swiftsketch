"""How much do the teachers' element strokes vary from image to image within a class? V2 against ControlSketch on
the same 120 training images of tools/train_refine_stages.py (CPU, from the teacher SVGs already there; the user's
request of 12/14: plan 2, the position, as the main measure and plan 1, the count, as a help).

Each stroke of a teacher's n-stroke SVG (512 canvas, the frame of the element references) is sampled at
POINTS points (uniform in t of each cubic segment). A point belongs to the smallest SAM 3 element mask (all the
effective parts of the run's meta.json but the outline, mapped as train_refine_stages.Reference) that contains it
after a dilation of SIGMA (4 px, the tolerance of R_elem); a point in no element mask is "other". A stroke is
assigned to the label of most of its points (a tie goes to the smaller mask). The elements measured are those of
R_elem (contour >= 30 px after removing the outline's 4 px), so eyes and nose are the ones of the R_elem tables.

Per (teacher, image, element):
    k          the number of strokes assigned to the element (plan 1)
    offset     the mean distance (px) of the assigned strokes' points to the element mask's boundary, and
               offset_norm = offset / sqrt(silhouette area) (plan 2; the object's size, not the element's, so that
               a tiny element like an eye does not blow it up)
    cx, cy     the centroid of the assigned strokes' points minus the mask's centroid, / sqrt(silhouette area)
               (plan 2: which part of the element the strokes sit on)
Spread within a class (per teacher, class, element): each image's deviation from the class median of that teacher:
|k - med|, |offset_norm - med|, |(cx, cy) - med| (Euclidean). The two teachers are compared on the same images,
paired (Wilcoxon signed-rank on the per image deviations; images where both teachers have a stroke on the element
for the position measures).

    assign N        OUT/teacher_spread/strokes_n<N>.csv, elements_n<N>.csv
    vis N CLS/STEM  OUT/teacher_spread/vis/n<N>_<stem>.png: the reference image, the element boundaries and the
                    strokes coloured by their element, V2 left, ControlSketch right
    summary N...    OUT/teacher_spread/summary.md

Usage: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 python tools/teacher_stroke_spread.py assign 16
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

OUT = trs.OUT / "teacher_spread"
TEACHERS = {"teacher_V2": "V2", "teacher_CS": "ControlSketch"}
POINTS = 64
SIGMA = 4.0
OTHER = "other"
ALIASES = {"eye": "eyes"}  # elephant's "eye" is reported with the other classes' "eyes"


# ---------------------------------------------------------------- geometry (no file access; tested)

def parse_paths(svg_text):
    """[array (segments, 4, 2)] of the cubic paths of an SVG ("M x y C x1 y1 x2 y2 x3 y3 [C ...]")"""
    out = []
    for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg_text):
        tokens = re.findall(r"[MC]|-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", d)
        if not tokens or tokens[0] != "M" or any(t == "M" for t in tokens[1:]):
            raise ValueError(f"not a single M ... C path: {d[:60]}")
        nums = [float(t) for t in tokens if t not in ("M", "C")]
        if (len(nums) - 2) % 6 or len(nums) < 8:
            raise ValueError(f"not cubic segments: {d[:60]}")
        start = np.array(nums[:2])
        segs = []
        for i in range(2, len(nums), 6):
            ctrl = np.array(nums[i:i + 6]).reshape(3, 2)
            segs.append(np.vstack([start, ctrl]))
            start = ctrl[-1]
        out.append(np.array(segs))
    return out


def sample_path(segs, points=POINTS):
    """(points, 2) of x, y along the cubic segments (uniform in t, the points split evenly over the segments)"""
    per = max(2, points // len(segs))
    t = np.linspace(0, 1, per)[:, None]
    pts = [(1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
           for p0, p1, p2, p3 in segs]
    return np.vstack(pts)


def label_points(pts, dilated, areas, shape):
    """the label of each point: the smallest (by area) dilated mask containing it, else OTHER"""
    h, w = shape
    xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    labels = np.array([OTHER] * len(pts), dtype=object)
    best = np.full(len(pts), np.inf)
    for name, m in dilated.items():
        hit = inside & m[yi, xi] & (areas[name] < best)
        labels[hit] = name
        best[hit] = areas[name]
    return labels


def assign_stroke(labels, areas):
    """(label, share): the label of most points, a tie to the smaller mask (OTHER counts as the largest)"""
    names, counts = np.unique(labels.astype(str), return_counts=True)
    top = counts.max()
    cands = [n for n, c in zip(names, counts) if c == top]
    label = min(cands, key=lambda n: areas.get(n, np.inf))
    return label, float(top / len(labels))


def median_deviation(values):
    """|v - median(v)| of each value (vectors: Euclidean distance to the coordinate-wise median)"""
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        return np.abs(v - np.median(v))
    return np.linalg.norm(v - np.median(v, axis=0), axis=1)


# ---------------------------------------------------------------- the references

class Masks:
    """element masks (original frame), their boundaries and the R_elem contours of a training image; the
    contours are checked against train_refine_stages.Reference"""

    def __init__(self):
        self.reference = trs.Reference("train")

    def __call__(self, cls, stem):
        import json

        from scipy.ndimage import binary_dilation, binary_erosion

        import swiftsketch_final_summary as summary
        from make_review_c2c3_figure import to_original

        outline, contours = self.reference(cls, stem)
        mask = trs.npz_mask("train", cls, stem)
        run = trs.run_dir("train", cls, stem)
        meta = json.loads((run / "meta.json").read_text())
        cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
        masks = np.load(cache / f"masks_{meta['segmentation_key']}.npz")
        names = list(masks["names"])
        config = summary.reframe(mask)
        disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= SIGMA
        full, dilated, areas, edges = {}, {}, {}, {}
        for name in trs.element_names(meta):
            if name not in names:
                continue
            m = to_original(masks[f"mask_{names.index(name):04d}"], config)
            if not m.any():
                continue
            full[name] = m
            dilated[name] = binary_dilation(m, disk)
            areas[name] = float(m.sum())
            edges[name] = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
        from scipy.ndimage import distance_transform_edt

        near_outline = distance_transform_edt(~outline) <= summary.SIGMA
        for name, c in contours.items():
            if not np.array_equal(c, edges[name] & ~near_outline):
                raise SystemExit(f"{cls}/{stem} {name}: the contour is not the Reference's")
        return {"shape": mask.shape, "scale": float(np.sqrt((mask > 0).sum())), "full": full, "dilated": dilated, "areas": areas, "edges": edges,
                "contours": contours, "outline": outline}


def teacher_text(teacher, cls, stem, n):
    return (trs.gen_dir("train", teacher) / cls / stem / f"n{n}_s0.svg").read_text()


def measure(ref, svg_text, n):
    """strokes [(label, share, points)], elements {name: row} of one teacher SVG on one image"""
    from scipy.ndimage import distance_transform_edt

    paths = parse_paths(svg_text)
    if len(paths) != n:
        raise SystemExit(f"{len(paths)} paths, not {n}")
    strokes = []
    for segs in paths:
        pts = sample_path(segs)
        label, share = assign_stroke(label_points(pts, ref["dilated"], ref["areas"], ref["shape"]), ref["areas"])
        strokes.append((label, share, pts))
    h, w = ref["shape"]
    rows = {}
    for name in ref["contours"]:
        m = ref["full"][name]
        area = ref["areas"][name]
        size = ref["scale"]
        ys, xs = np.nonzero(m)
        mc = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
        own = [p for lab, _, p in strokes if lab == name]
        row = {"element": ALIASES.get(name, name), "mask_name": name, "contour_px": int(ref["contours"][name].sum()),
               "area": int(area), "k": len(own), "offset": "", "offset_norm": "", "cx": "", "cy": ""}
        if own:
            pts = np.vstack(own)
            dist = distance_transform_edt(~ref["edges"][name])
            xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
            off = float(dist[yi, xi].mean())
            c = (pts.mean(axis=0) - mc) / size
            row.update(offset=off, offset_norm=off / size, cx=float(c[0]), cy=float(c[1]))
        rows[name] = row
    return strokes, rows


# ---------------------------------------------------------------- commands

def assign(n):
    masks = Masks()
    OUT.mkdir(parents=True, exist_ok=True)
    srows, erows = [], []
    for cls, f in trs.items("train"):
        stem = Path(f).stem
        ref = masks(cls, stem)
        for teacher in TEACHERS:
            strokes, rows = measure(ref, teacher_text(teacher, cls, stem, n), n)
            for i, (label, share, _) in enumerate(strokes):
                srows.append({"teacher": teacher, "n": n, "class": cls, "sample": stem, "stroke": i,
                              "label": ALIASES.get(label, label), "share": share,
                              "measured": label in ref["contours"]})
            for row in rows.values():
                erows.append({"teacher": teacher, "n": n, "class": cls, "sample": stem, **row})
    for name, rows in (("strokes", srows), ("elements", erows)):
        path = OUT / f"{name}_n{n}.csv"
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} rows -> {path}")
    return 0


def vis(n, targets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    masks = Masks()
    (OUT / "vis").mkdir(parents=True, exist_ok=True)
    palette = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("Dark2").colors)
    for target in targets:
        cls, stem = target.split("/")
        ref = masks(cls, stem)
        image = np.asarray(Image.open(trs.refs_dir("train") / cls / f"{stem}.png").convert("L"), dtype=float)
        names = sorted(ref["full"], key=lambda k: -ref["areas"][k])
        colour = {name: palette[i % len(palette)] for i, name in enumerate(names)}
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.6))
        for ax, teacher in zip(axes, TEACHERS):
            strokes, rows = measure(ref, teacher_text(teacher, cls, stem, n), n)
            ax.imshow(image, cmap="gray", alpha=0.25, vmin=0, vmax=255)
            for name in names:
                ys, xs = np.nonzero(ref["edges"][name])
                ax.scatter(xs, ys, s=0.4, color=colour[name], alpha=0.5 if name in ref["contours"] else 0.15)
            ys, xs = np.nonzero(ref["outline"])
            ax.scatter(xs, ys, s=0.3, color="0.6")
            for i, (label, share, pts) in enumerate(strokes):
                c = colour.get(label, "black")
                ax.plot(pts[:, 0], pts[:, 1], color=c, lw=2.2, ls="-" if label != OTHER else "--")
                ax.text(*pts[len(pts) // 2], str(i), fontsize=7, color=c)
            text = [f"{r['mask_name']}: k={r['k']}" + (f", off={r['offset']:.1f}px ({r['offset_norm']:.2f})"
                                                       if r["k"] else "") for r in rows.values()]
            other = sum(1 for lab, _, _ in strokes if lab == OTHER)
            unmeasured = sum(1 for lab, _, _ in strokes if lab not in ref["contours"] and lab != OTHER)
            ax.set_title(f"{TEACHERS[teacher]} n={n}  other={other} unmeasured-element={unmeasured}", fontsize=10)
            ax.text(5, 507, "\n".join(text), fontsize=7, va="bottom", family="monospace",
                    bbox={"facecolor": "white", "alpha": 0.7, "lw": 0})
            ax.set_xlim(0, 512)
            ax.set_ylim(512, 0)
            ax.axis("off")
        handles = [plt.Line2D([], [], color=colour[k], lw=3, label=k) for k in names]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(names), 8), fontsize=8)
        fig.suptitle(f"{cls}/{stem}: element boundaries (dots; faint = not in R_elem) and strokes by element "
                     f"(dashed = other)", fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        path = OUT / "vis" / f"n{n}_{stem}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(path)
    return 0


def load(n):
    return list(csv.DictReader((OUT / f"elements_n{n}.csv").open(newline="")))


def spreads(rows):
    """{(teacher, class, element): {sample: {"k", "dk", "off", "doff", "dc"}}}: the per image values and their
    deviations from the class median of that teacher (position: only the images with a stroke on the element)"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["teacher"], r["class"], r["element"])].append(r)
    out = {}
    for key, rs in groups.items():
        k = [int(r["k"]) for r in rs]
        d = {r["sample"]: {"k": int(r["k"]), "dk": float(v)} for r, v in zip(rs, median_deviation(k))}
        pos = [r for r in rs if int(r["k"])]
        if len(pos) >= 3:
            off = median_deviation([float(r["offset_norm"]) for r in pos])
            cen = median_deviation([[float(r["cx"]), float(r["cy"])] for r in pos])
            for r, a, b in zip(pos, off, cen):
                d[r["sample"]].update(off=float(r["offset_norm"]), doff=float(a), dc=float(b))
        out[key] = d
    return out


def paired(sp, elements, field):
    """per image pairs (V2, CS) of a deviation over the classes and the elements given"""
    a, b = [], []
    for (teacher, cls, el), d in sp.items():
        if teacher != "teacher_V2" or el not in elements:
            continue
        other = sp.get(("teacher_CS", cls, el), {})
        for s, v in d.items():
            if field in v and field in other.get(s, {}):
                a.append(v[field])
                b.append(other[s][field])
    return np.array(a), np.array(b)


def summary(ns):
    from scipy.stats import wilcoxon

    lines = ["# 教師の構成要素の線のばらつき（学習画像 120 枚、V2 と ControlSketch、同じ画像で対応あり）", "",
             "tools/teacher_stroke_spread.py。線は SAM 3 の要素のマスク（4 px 膨らませる）のうち、点の多くが入る"
             "いちばん小さいものに割り当てる。ばらつき = 各画像の値と、同じ教師・同じクラスの中央値との差の絶対値。",
             "位置のずれ = 割り当てた線の点から要素のマスクの境界までの平均の距離 ÷ √（物体のシルエットの面積）。"
             "重心のずれ = 線の点の重心とマスクの重心の差 ÷ √（シルエットの面積）（2 次元）。p は Wilcoxon の符号順位（対応あり）。", ""]
    focus = {"eyes": {"eyes"}, "nose": {"nose"}}
    for n in ns:
        rows = load(n)
        sp = spreads(rows)
        all_el = {r["element"] for r in rows}
        groups = {**focus, "目・鼻を除く": all_el - {"eyes", "nose"}, "すべての要素": all_el}
        lines += [f"## n = {n}", "", "| 要素 | 教師 | 線の本数の平均 | 0 本の割合 | 本数のばらつき | 位置のずれの平均 "
                  "| 位置のずれのばらつき | 重心のずれのばらつき |", "|---|---|---|---|---|---|---|---|"]
        tests = []
        for gname, els in groups.items():
            for teacher, tname in TEACHERS.items():
                vals = [v for (t, _, e), d in sp.items() if t == teacher and e in els for v in d.values()]
                ks = [v["k"] for v in vals]
                offs = [v["off"] for v in vals if "off" in v]
                f = lambda key: np.mean([v[key] for v in vals if key in v]) if any(key in v for v in vals) else np.nan
                lines.append(f"| {gname} | {tname} | {np.mean(ks):.2f} | {np.mean(np.array(ks) == 0):.2f} | "
                             f"{f('dk'):.2f} | {np.mean(offs):.3f} | {f('doff'):.3f} | {f('dc'):.3f} |")
            for field, label in (("dk", "本数のばらつき"), ("doff", "位置のずれのばらつき"), ("dc", "重心のずれのばらつき")):
                a, b = paired(sp, els, field)
                diff = a - b
                p = wilcoxon(a, b).pvalue if len(a) and np.any(diff) else np.nan
                tests.append(f"| {gname} | {label} | {len(a)} | {a.mean():.3f} | {b.mean():.3f} | "
                             f"{np.mean(diff > 0):.2f} / {np.mean(diff < 0):.2f} | {p:.2g} |")
        lines += ["", f"対応ありの比較（n = {n}、画像 × 要素の組）", "",
                  "| 要素 | 指標 | 組の数 | V2 | ControlSketch | V2 が大きい / 小さい割合 | p |",
                  "|---|---|---|---|---|---|---|", *tests, ""]
        per_class = ["| クラス | 要素 | 教師 | 本数の平均 | 本数のばらつき | 位置のずれのばらつき | 画像数（線あり） |",
                     "|---|---|---|---|---|---|---|"]
        for (teacher, cls, el), d in sorted(sp.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
            if el not in ("eyes", "nose"):
                continue
            v = list(d.values())
            doff = [x["doff"] for x in v if "doff" in x]
            per_class.append(f"| {cls} | {el} | {TEACHERS[teacher]} | {np.mean([x['k'] for x in v]):.2f} | "
                             f"{np.mean([x['dk'] for x in v]):.2f} | "
                             f"{np.mean(doff) if doff else float('nan'):.3f} | {len(v)}（{len(doff)}） |")
        strokes = list(csv.DictReader((OUT / f"strokes_n{n}.csv").open(newline="")))
        share = ["| 教師 | 測る要素へ | 測らない要素へ | other |", "|---|---|---|---|"]
        for teacher, tname in TEACHERS.items():
            s = [r for r in strokes if r["teacher"] == teacher]
            m = np.mean([r["measured"] == "True" for r in s])
            o = np.mean([r["label"] == OTHER for r in s])
            share.append(f"| {tname} | {m:.2f} | {1 - m - o:.2f} | {o:.2f} |")
        lines += [f"クラスごとの eyes・nose（n = {n}）", "", *per_class, "",
                  f"線の割り当て先の割合（n = {n}）", "", *share, ""]
    path = OUT / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    print(path)
    return 0


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "assign":
        return assign(int(args[0]))
    if cmd == "vis":
        return vis(int(args[0]), args[1:])
    if cmd == "summary":
        return summary([int(a) for a in args])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
