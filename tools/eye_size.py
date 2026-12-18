"""Does the size of the eyes decide whether the students lose them? (the user's request of 12/18: is it the spatial
resolution?) CPU only, from existing outputs.

Images: the 120 training images and opt120 of tools/train_refine_stages.py (the 119 + 119 with an eyes element of
R_elem). Eye mask: the SAM 3 mask of "eyes" (elephant: "eye") of the image's optimization run, mapped to the
original 512 frame as train_refine_stages.Reference does. Sizes of it:
    area_512           pixels of the mask (all eyes together)
    comps              its 8-connected components of >= MIN_COMP px
    eye_area_512       area of the largest component (one eye)
    eye_short_512      the shorter side of the largest component's bounding box
    *_224              the same at the model input (the 512 image resized to 224: x 224/512, area x (224/512)^2)
    eye_short_cells    eye_short_224 / 16: cells of the 14 x 14 CLIP RN101 feature map (16 px a cell at 224)
    cells_touched      the 14 x 14 cells the whole eye mask touches (on the 224 grid)
Stroke counts and eye recall are not recomputed: they are the rows of outputs/swiftsketch_eval/tolerance_strokes
(strokes_per_image.csv: teacher_stroke_spread's assignment; tol_per_image.csv: eyes recall at 4 px), the same
method as before. Models: raw_iii500 ((iii) 500 before refinement), iii500 (after), F1; against teacher_V2.

    measure     OUT/sizes.csv (one row per image; resumable: images already there are skipped)
    analyze     OUT/quartiles.csv, OUT/spearman.csv
    tables      OUT/report_tables.md
OUT = outputs/swiftsketch_eval/eye_size. Run with CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 10.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

OUT = trs.EV / "eye_size"
TS = trs.EV / "tolerance_strokes"
EYE_NAMES = ("eyes", "eye")
MIN_COMP = 4
INPUT, CANVAS, CELL = 224, 512, 16
NS = (16, 24, 32)
MODELS = ("raw_iii500", "iii500", "F1")
TEACHER = "teacher_V2"
NAMES = {"raw_iii500": "(iii) 500 精製の前", "iii500": "(iii) 500 精製の後", "F1": "F1", TEACHER: "教師 V2"}
FIELDS = ["set", "class", "sample", "eye_name", "area_512", "comps", "eye_area_512", "eye_short_512",
          "eye_long_512", "area_224", "eye_area_224", "eye_short_224", "eye_short_cells", "cells_touched"]
MEASURES = ("eye_short_224", "eye_area_224", "area_224", "cells_touched")


# ---------------------------------------------------------------- geometry (no file access)

def mask_sizes(mask, min_comp=MIN_COMP, scale=INPUT / CANVAS, cell=CELL):
    """the size fields of a boolean mask on the 512 canvas (None if empty)"""
    from scipy.ndimage import find_objects, label

    if not mask.any():
        return None
    lab, k = label(mask, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())[1:]
    big = int(np.argmax(sizes))
    sl = find_objects(lab)[big]
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    ys, xs = np.nonzero(mask)
    gy = np.floor((ys + 0.5) * scale / cell).astype(int)
    gx = np.floor((xs + 0.5) * scale / cell).astype(int)
    return {"area_512": int(mask.sum()), "comps": int((sizes >= min_comp).sum()),
            "eye_area_512": int(sizes[big]), "eye_short_512": int(min(h, w)), "eye_long_512": int(max(h, w)),
            "area_224": float(mask.sum() * scale ** 2), "eye_area_224": float(sizes[big] * scale ** 2),
            "eye_short_224": float(min(h, w) * scale), "eye_short_cells": float(min(h, w) * scale / cell),
            "cells_touched": int(len(set(zip(gy.tolist(), gx.tolist()))))}


def quartile_of(values):
    """quartile index 0..3 of each value (by rank, ties by order), as equal in count as possible"""
    order = np.argsort(np.asarray(values), kind="stable")
    q = np.empty(len(values), dtype=int)
    q[order] = np.arange(len(values)) * 4 // len(values)
    return q


# ---------------------------------------------------------------- measure

def eye_mask(image_set, cls, stem):
    import swiftsketch_final_summary as summary
    from make_review_c2c3_figure import to_original

    run = trs.run_dir(image_set, cls, stem)
    meta = json.loads((run / "meta.json").read_text())
    cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
    masks = np.load(cache / f"masks_{meta['segmentation_key']}.npz")
    names = list(masks["names"])
    config = summary.reframe(trs.npz_mask(image_set, cls, stem))
    found = [n for n in trs.element_names(meta) if n in EYE_NAMES and n in names]
    if not found:
        return None, None
    m = np.zeros((CANVAS, CANVAS), dtype=bool)
    for n in found:
        m |= to_original(masks[f"mask_{names.index(n):04d}"], config)
    return "+".join(found), m


def measure():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sizes.csv"
    done = set()
    if path.exists():
        done = {(r["set"], r["sample"]) for r in csv.DictReader(path.open(newline=""))}
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for image_set in trs.SETS:
            for cls, fname in trs.items(image_set):
                stem = Path(fname).stem
                if (image_set, stem) in done:
                    continue
                name, m = eye_mask(image_set, cls, stem)
                row = {"set": image_set, "class": cls, "sample": stem, "eye_name": name or ""}
                s = mask_sizes(m) if m is not None else None
                row.update(s or {})
                w.writerow(row)
                f.flush()
                print(image_set, stem, name, s and s["eye_short_224"], flush=True)
    return 0


# ---------------------------------------------------------------- analyze

def load_inputs():
    sizes = {(r["set"], r["sample"]): r for r in csv.DictReader((OUT / "sizes.csv").open(newline="")) if r["area_512"]}
    k = defaultdict(int)  # (set, method, n, sample) -> eye strokes
    have = set()
    for r in csv.DictReader((TS / "strokes_per_image.csv").open(newline="")):
        if r["element"] == "eyes" and r["method"] in (*MODELS, TEACHER):
            k[(r["set"], r["method"], int(r["n"]), r["sample"])] += int(r["k"])
            have.add((r["set"], r["sample"]))
    rec = {}
    for r in csv.DictReader((TS / "tol_per_image.csv").open(newline="")):
        if r["group"] == "trs" and r["tol"] == "4" and r["method"] in (*MODELS, TEACHER) and r["eyes"] != "nan":
            rec[(r["set"], r["method"], int(r["n"]), r["sample"])] = float(r["eyes"])
    keys = sorted(x for x in sizes if x in have)
    return sizes, k, rec, keys


def group_stats(keys, k, rec, n):
    """per model: ratio of mean eye strokes, share with >= 1, eye retention (4 px); teacher's mean k and share"""
    tk = np.array([k[(s, TEACHER, n, x)] for s, x in keys], dtype=float)
    out = {"teacher_k": tk.mean(), "teacher_share": (tk >= 1).mean()}
    for m in MODELS:
        sk = np.array([k[(s, m, n, x)] for s, x in keys], dtype=float)
        both = [(rec[(s, m, n, x)], rec[(s, TEACHER, n, x)]) for s, x in keys
                if (s, m, n, x) in rec and (s, TEACHER, n, x) in rec]
        sr, tr = np.array(both).T
        out[m] = {"k": sk.mean(), "ratio": sk.mean() / tk.mean(), "share": (sk >= 1).mean(),
                  "ret": sr.mean() / tr.mean(), "rec": sr.mean(), "trec": tr.mean()}
    return out


def spearman_rows(sizes, k, rec, keys):
    from scipy.stats import spearmanr

    rows = []
    for meas in MEASURES:
        for n in (*NS, "all"):
            ns = NS if n == "all" else (n,)
            for m in MODELS:
                for target in ("k_ratio", "k_diff", "ret"):
                    xs, ys, cl = [], [], []
                    for nn in ns:
                        for s, x in keys:
                            tk, sk = k[(s, TEACHER, nn, x)], k[(s, m, nn, x)]
                            if target == "k_ratio":
                                if tk < 1:
                                    continue
                                y = sk / tk
                            elif target == "k_diff":
                                y = sk - tk
                            else:
                                a, b = rec.get((s, m, nn, x)), rec.get((s, TEACHER, nn, x))
                                if a is None or b is None or b <= 0:
                                    continue
                                y = a / b
                            xs.append(float(sizes[(s, x)][meas]))
                            ys.append(y)
                            cl.append(sizes[(s, x)]["class"])
                    rho, p = spearmanr(xs, ys)
                    # within class: mean of the per class rho, weighted by the images
                    wr = []
                    for c in sorted(set(cl)):
                        idx = [i for i, v in enumerate(cl) if v == c]
                        if len(idx) >= 8 and len({xs[i] for i in idx}) > 1 and len({ys[i] for i in idx}) > 1:
                            wr.append((spearmanr([xs[i] for i in idx], [ys[i] for i in idx])[0], len(idx)))
                    within = sum(r * w for r, w in wr) / sum(w for _, w in wr) if wr else float("nan")
                    rows.append({"measure": meas, "n": n, "model": m, "target": target, "pairs": len(xs),
                                 "rho": rho, "p": p, "rho_within_class": within})
    return rows


def analyze():
    sizes, k, rec, keys = load_inputs()
    nofish = [x for x in keys if sizes[x]["class"] != "fish"]
    qs = {"all": dict(zip(keys, quartile_of([float(sizes[x]["eye_short_224"]) for x in keys]))),
          "nofish": dict(zip(nofish, quartile_of([float(sizes[x]["eye_short_224"]) for x in nofish])))}
    qrows = []
    # quartiles of all 238 images (scope both / train / heldout: the images of that set in each of them), and
    # quartiles drawn again without fish (fish has the largest eyes: 37 of the 59 of the top quartile)
    for scope, base, sel in (("both", "all", lambda s: True), ("train", "all", lambda s: s == "train"),
                             ("heldout", "all", lambda s: s == "heldout"), ("nofish", "nofish", lambda s: True)):
        for qi in range(4):
            ks = [x for x, qq in qs[base].items() if qq == qi and sel(x[0])]
            if not ks:
                continue
            sv = [float(sizes[x]["eye_short_224"]) for x in ks]
            cls = defaultdict(int)
            for x in ks:
                cls[sizes[x]["class"]] += 1
            for n in NS:
                g = group_stats(ks, k, rec, n)
                for m in MODELS:
                    qrows.append({"scope": scope, "quartile": qi + 1, "images": len(ks), "short_min": min(sv),
                                  "short_max": max(sv), "short_median": float(np.median(sv)),
                                  "cells_median": float(np.median(sv)) / CELL,
                                  "area_median": float(np.median([float(sizes[x]["eye_area_224"]) for x in ks])),
                                  "classes": " ".join(f"{c}:{v}" for c, v in sorted(cls.items())), "n": n,
                                  "model": m, "teacher_k": g["teacher_k"], "teacher_share": g["teacher_share"],
                                  **{f"student_{a}": g[m][a] for a in ("k", "ratio", "share", "ret", "rec", "trec")}})
    with (OUT / "quartiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrows[0]))
        w.writeheader()
        w.writerows(qrows)
    sp = spearman_rows(sizes, k, rec, keys)
    with (OUT / "spearman.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sp[0]))
        w.writeheader()
        w.writerows(sp)
    print(f"{len(keys)} images; {len(qrows)} quartile rows; {len(sp)} spearman rows")
    return 0


# ---------------------------------------------------------------- tables

def tables():
    """OUT/report_tables.md: the quartile and Spearman tables (the conclusion of report.md is written by hand)"""
    qr = list(csv.DictReader((OUT / "quartiles.csv").open(newline="")))
    sp = list(csv.DictReader((OUT / "spearman.csv").open(newline="")))
    f2 = lambda v: f"{float(v):.2f}"  # noqa: E731
    md = []
    for scope, title in (("both", "238 枚（学習画像 119・opt120 119）"), ("nofish", "fish を除く 198 枚（四分位を引き直す）")):
        rows = [r for r in qr if r["scope"] == scope]
        md += [f"## 目の大きさの四分位：{title}", "", "| 組 | 枚数 | 短辺 224 px | 中央値 | CLIP マス | 面積 224 px² | クラス |",
               "|---|---|---|---|---|---|---|"]
        for qi in "1234":
            r = next(x for x in rows if x["quartile"] == qi)
            md.append(f"| Q{qi} | {r['images']} | {float(r['short_min']):.1f}〜{float(r['short_max']):.1f} | "
                      f"{float(r['short_median']):.1f} | {float(r['cells_median']):.2f} | {float(r['area_median']):.0f} | "
                      f"{r['classes'].replace(' ', '、').replace(':', ' ')} |")
        md.append("")
        for key, label, teacher in (("student_ratio", "目の本数の教師比", "teacher_k"),
                                    ("student_share", "目に 1 本以上ある画像の割合", "teacher_share"),
                                    ("student_ret", "目の保持率（4 px）", "trec")):
            md += [f"### {label}（{title}）", "", "| 組 | n | 教師 | 精製の前 | 精製の後 | F1 |", "|---|---|---|---|---|---|"]
            for qi in "1234":
                for n in map(str, NS):
                    rr = {r["model"]: r for r in rows if r["quartile"] == qi and r["n"] == n}
                    tv = rr["iii500"]["student_trec"] if teacher == "trec" else rr["iii500"][teacher]
                    md.append(f"| Q{qi} | {n} | {f2(tv)} | " + " | ".join(f2(rr[m][key]) for m in MODELS) + " |")
            md.append("")
        md.append("教師の列：本数比の表は教師の目の本数の平均、1 本以上の表は教師の割合、保持率の表は教師の目の再現率（4 px）。")
        md.append("")
    md += ["## Spearman（目の短辺 224 px と、画像ごとの値）", "",
           "本数比は教師の目が 1 本以上の画像だけ。保持率は生徒 ÷ 教師の目の再現率（教師が 0 の画像を除く）。"
           "ρ（p）、[ ] はクラスごとの ρ を枚数で重み付けした平均（クラスの違いを除いた値）。", "",
           "| モデル | 値 | n = 16 | n = 24 | n = 32 | 3 つまとめて |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for t, tl in (("k_ratio", "本数比"), ("ret", "保持率")):
            cells = []
            for n in (*map(str, NS), "all"):
                r = next(x for x in sp if x["measure"] == "eye_short_224" and x["n"] == n and x["model"] == m
                         and x["target"] == t)
                cells.append(f"{float(r['rho']):+.2f}（{float(r['p']):.1g}）[{float(r['rho_within_class']):+.2f}]")
            md.append(f"| {NAMES[m]} | {tl} | " + " | ".join(cells) + " |")
    md.append("")
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    print(OUT / "report_tables.md")
    return 0


if __name__ == "__main__":
    sys.exit({"measure": measure, "analyze": analyze, "tables": tables}[sys.argv[1]]())
