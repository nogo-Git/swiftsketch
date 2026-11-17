"""Teachers of (iii) with the strokes in a fixed order of parts (CPU only).

The V2 teacher (outputs/swiftsketch_data/v2_teacher_3000_final, lists/v2_3000_final.txt, checked
against its manifest.json first) is reordered per n (svg_16s / 24s / 32s):

part of a stroke   CURVE_SAMPLES (16) points along the arc of the teacher's final curve (as the
                   weighted L_points, tools/points_weight.py); the share of them within D (4) px of
                   - the outline: the boundary of the foreground mask of the npz
                   - each element contour of R_elem (tools/points_weight.element_contours: the SAM 3
                     mask of the element, its boundary minus the pixels within 4 px of the outline,
                     elements with < 30 contour pixels left out)
                   the largest share gives the part (ties: the outline, then the class table's
                   order); "other" when the largest share is < FRAC (0.5). No assignment of the
                   initialization is used.
order              outline strokes, then element strokes, then the other strokes;
                   - the elements in the order of configs/element_weights_v2/<class>.json
                     (include true; an element not in the table after them, by name)
                   - the outline strokes by the angle of their centre (the mean of the 16 points)
                     seen from the centroid of the foreground mask, from straight up clockwise
                   - strokes of one element, and the other strokes, keep the base order
base order         the order the current training uses: ncond/data_n.py sorts every teacher by
                   utils.sort_strokes(contour_and_attn) (the pixels on a thick contour of the mask,
                   then the attention) when it builds the data; read here from the data cache of
                   the 3,000-image (iii) run (outputs/swiftsketch_runs_3000/cond_iii/diffusion/
                   data.pt, the same list and files) by matching its points to the SVG's paths

The new npz (every key as the original, the three SVGs with their <path> elements reordered and
nothing else changed) go to outputs/swiftsketch_data/v2_teacher_3000_ordered/<class>/<file>, with
manifest.json (sha256 of each new npz, its source and the source's sha256). The training must read
them with --sort_by no_sorting (tools/swiftsketch_pipeline_order.py).

    build         the parts, the orders and the new npz -> OUT/strokes.csv (one row per stroke),
                  OUT/order_check.json
    stats         the share of outline / element / other strokes per class and n; the alignment:
                  the entropy (bits) of the part at each stroke index across the images of a class,
                  in the SVG order, the base order (the current training) and the new order
                  -> OUT/parts.csv, OUT/entropy.csv, OUT/report.md
    figure        a few teachers: input, base order, new order (index as the shade of the colour),
                  the parts -> OUT/figure_order.png
    check_render  every teacher (3,000 x 3 n) rendered from the original and the reordered SVG as the
                  training renders it (utils.rander_image_from_points, 224 px, CPU): pixel max diff
                  -> OUT/render_check.json

OUT = outputs/stroke_order.
Usage: python tools/stroke_order.py build | stats | figure | check_render
"""

import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import points_weight as pw  # noqa: E402

OUT = REPO / "outputs/stroke_order"
LIST = pw.LISTS["v2"][0]
SRC = pw.V2_FINAL
DST = REPO / "outputs/swiftsketch_data/v2_teacher_3000_ordered"
DATA_PT = REPO / "outputs/swiftsketch_runs_3000/cond_iii/diffusion/data.pt"
TABLES = REPO / "configs/element_weights_v2"
D = 4.0
FRAC = 0.5
NS = pw.NS
SIZE = pw.SIZE
CANVAS, SCALING = 224, 2.0  # the training's canvas and scaling factor (ncond/train_n.py defaults)
PATH_RE = re.compile(r"<path\b[^>]*/>")


def table_order(cls):
    elements = json.loads((TABLES / f"{cls}.json").read_text())["elements"]
    return [k for k, v in elements.items() if v.get("include")]


def split_svg(svg):
    """(head, [path elements], [separators], tail): svg == head + p0 + s0 + p1 + ... + p_last + tail"""
    found = list(PATH_RE.finditer(svg))
    paths = [m.group(0) for m in found]
    seps = [svg[a.end():b.start()] for a, b in zip(found, found[1:])]
    return svg[:found[0].start()], paths, seps, svg[found[-1].end():]


def reorder_svg(svg, order):
    head, paths, seps, tail = split_svg(svg)
    if sorted(order) != list(range(len(paths))):
        raise ValueError("not a permutation of the paths")
    new = [paths[i] for i in order]
    body = new[0] + "".join(s + p for s, p in zip(seps, new[1:]))
    return head + body + tail


def base_orders():
    """{(class, file, n): [svg index of each position of the training data]} from the data cache"""
    import torch

    rows = pw.rows_of(LIST)
    cache = torch.load(DATA_PT, map_location="cpu")
    meta = cache["meta"]
    if meta["list_sha256"] != hashlib.sha256(LIST.read_text().encode()).hexdigest() \
            or Path(meta["root"]) != SRC.resolve() or meta["sort_by"] != "contour_and_attn" \
            or meta["keys"] != [f"svg_{n}s" for n in NS] or meta["canvas"] != [CANVAS, CANVAS] \
            or meta["scaling_factor"] != SCALING:
        raise SystemExit(f"{DATA_PT}: built for other data: {meta}")
    points = cache["points"]
    if len(points) != len(rows) * len(NS):
        raise SystemExit(f"{DATA_PT}: {len(points)} samples, expected {len(rows) * len(NS)}")
    return [(cache["feature_index"][i], cache["n"][i], points[i].numpy().astype(np.float64)) for i in range(len(points))]


def match(svg_pts, data_pts):
    """data_pts (n, 4, 2) normalized -> the svg index of each data stroke (a permutation), max error px"""
    p512 = (data_pts / SCALING + 1) / 2 * SIZE
    cost = np.abs(p512[:, None] - svg_pts[None]).reshape(len(p512), len(svg_pts), -1).max(axis=2)
    order = cost.argmin(axis=1)
    if sorted(order) != list(range(len(svg_pts))):
        raise ValueError("no one-to-one match")
    return [int(i) for i in order], float(cost[np.arange(len(order)), order].max())


def _one(job):
    cls, f, base = job  # base: {n: order}
    with np.load(SRC / cls / f, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    mask = np.asarray(arrays["mask"], dtype=np.float32)
    fg = mask > 0
    outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
    dist_outline = distance_transform_edt(~outline)
    contours, run = pw.element_contours(cls, Path(f).stem, mask)
    table = table_order(cls)
    names = [e for e in table if e in contours] + sorted(e for e in contours if e not in table)
    dists = [distance_transform_edt(~contours[e]) for e in names]
    ys, xs = np.nonzero(fg)
    cx, cy = xs.mean(), ys.mean()
    rows, new_svgs = [], {}
    for n in NS:
        svg = str(arrays[f"svg_{n}s"])
        pts, size = pw.svg_points(svg)
        if size != SIZE or pts.shape != (n, 4, 2) or len(split_svg(svg)[1]) != n:
            raise SystemExit(f"{cls}/{f} n{n}: canvas {size}, points {pts.shape}")
        samples = pw.curve_samples(pts)  # (n, 16, 2)
        f_out = pw.near_contours(samples, dist_outline, D).mean(axis=1)
        f_el = np.stack([pw.near_contours(samples, dd, D).mean(axis=1) for dd in dists], 1) if names else np.zeros((n, 0))
        allf = np.concatenate([f_out[:, None], f_el], 1)  # (n, 1 + elements)
        best = allf.argmax(axis=1)  # ties: the first (outline, then the table's order)
        part = ["other" if allf[i, best[i]] < FRAC - 1e-9 else ("outline" if best[i] == 0 else names[best[i] - 1])
                for i in range(n)]
        centre = samples.mean(axis=1)
        angle = np.mod(np.arctan2(centre[:, 0] - cx, -(centre[:, 1] - cy)), 2 * math.pi)  # up = 0, clockwise
        pos_base = {s: k for k, s in enumerate(base[n])}
        outline_ids = sorted((i for i in range(n) if part[i] == "outline"), key=lambda i: (angle[i], pos_base[i]))
        element_ids = [i for e in names for i in base[n] if part[i] == e]
        other_ids = [i for i in base[n] if part[i] == "other"]
        new = outline_ids + element_ids + other_ids
        if sorted(new) != list(range(n)):
            raise SystemExit(f"{cls}/{f} n{n}: the new order is not a permutation")
        new_svgs[n] = reorder_svg(svg, new)
        moved, _ = pw.svg_points(new_svgs[n])
        if not np.array_equal(moved, pts[new]):
            raise SystemExit(f"{cls}/{f} n{n}: the reordered SVG does not hold the same paths")
        pos_new = {s: k for k, s in enumerate(new)}
        for i in range(n):
            j = best[i]
            rows.append({"class": cls, "file": f, "n": n, "svg_index": i, "base_pos": pos_base[i], "new_pos": pos_new[i],
                         "part": part[i], "category": part[i] if part[i] in ("outline", "other") else "element",
                         "outline_frac": round(float(f_out[i]), 4),
                         "best_element": names[int(f_el[i].argmax())] if names else "",
                         "best_element_frac": round(float(f_el[i].max()), 4) if names else 0.0,
                         "angle_deg": round(math.degrees(angle[i]), 2)})
    for n in NS:
        arrays[f"svg_{n}s"] = np.array(new_svgs[n])
    out = DST / cls / f
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out)
    with np.load(out, allow_pickle=True) as z:  # every other key unchanged
        for k, v in arrays.items():
            if z[k].dtype != v.dtype or not np.array_equal(z[k], v):
                raise SystemExit(f"{out} {k}: not written as given")
    return cls, f, rows, names, hashlib.sha256(out.read_bytes()).hexdigest(), str(run.relative_to(REPO))


def build():
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    rows = pw.rows_of(LIST)
    groups = pw.check_manifest(rows)
    print(f"manifest: {sum(groups.values())}/{len(rows)} matched {groups}", flush=True)
    src_manifest = json.loads((SRC / "manifest.json").read_text())["files"]
    base, errors = defaultdict(dict), []
    for k, n, data_pts in base_orders():
        c, f = rows[k]
        with np.load(SRC / c / f, allow_pickle=True) as z:
            svg_pts, _ = pw.svg_points(str(z[f"svg_{n}s"]))
        order, err = match(svg_pts, data_pts)
        base[(c, f)][n] = order
        errors.append(err)
    print(f"base order from {DATA_PT}: {len(errors)} samples, max point error {max(errors):.2e} px", flush=True)
    files, table, elements_seen = {}, [], {}
    jobs = [(c, f, base[(c, f)]) for c, f in rows]
    with ProcessPoolExecutor(16) as ex:
        for i, (c, f, rs, names, sha, run) in enumerate(ex.map(_one, jobs, chunksize=4)):
            table += rs
            elements_seen[f"{c}/{f}"] = names
            files[f"{c}/{f}"] = {"source": str((SRC / c / f).resolve()), "source_sha256": src_manifest[f"{c}/{f}"]["sha256"],
                                 "sha256": sha, "group": src_manifest[f"{c}/{f}"]["group"], "sam3_run": run}
            if i % 500 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    (DST / "manifest.json").write_text(json.dumps({"list": str(LIST.resolve()), "from": str(SRC), "rule": __doc__.split(
        "\n\n")[1], "files": files}, indent=1, ensure_ascii=False))
    with (OUT / "strokes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    unknown = sorted({e for c_f, names in elements_seen.items() for e in names if e not in table_order(c_f.split("/")[0])})
    (OUT / "order_check.json").write_text(json.dumps({
        "images": len(rows), "manifest_groups": groups, "samples": len(errors), "base_match_max_error_px": max(errors),
        "elements_not_in_table": unknown}, indent=2, ensure_ascii=False))
    print(f"{DST}: {len(files)} npz; elements not in the tables: {unknown}")
    return 0


def entropy(labels):
    c = Counter(labels)
    tot = sum(c.values())
    return -sum(v / tot * math.log2(v / tot) for v in c.values())


def stats():
    rows = list(csv.DictReader((OUT / "strokes.csv").open()))
    for r in rows:
        for k in ("n", "svg_index", "base_pos", "new_pos"):
            r[k] = int(r[k])
    classes = sorted({r["class"] for r in rows})
    parts = []
    for n in NS:
        for c in classes + ["全体"]:
            rs = [r for r in rows if r["n"] == n and c in ("全体", r["class"])]
            cnt = Counter(r["category"] for r in rs)
            parts.append({"n": n, "class": c, "strokes": len(rs), **{k: cnt[k] / len(rs) for k in ("outline", "element", "other")},
                          "images_no_element": len({(r["class"], r["file"]) for r in rs})
                          - len({(r["class"], r["file"]) for r in rs if r["category"] == "element"})})
    ent = []
    orders = (("svg", "svg_index"), ("base", "base_pos"), ("new", "new_pos"))
    by = defaultdict(list)
    for r in rows:
        by[(r["class"], r["n"])].append(r)
    for n in NS:
        for c in classes:
            rs = by[(c, n)]
            for level, key in (("part", "part"), ("category", "category")):
                rec = {"n": n, "class": c, "level": level}
                for name, pos in orders:
                    at = defaultdict(list)
                    for r in rs:
                        at[r[pos]].append(r[key])
                    hs = [entropy(at[k]) for k in range(n)]
                    rec[name] = sum(hs) / n
                    # the agreement: the share of strokes whose part is the most common part at its index
                    rec[f"{name}_mode_share"] = sum(Counter(at[k]).most_common(1)[0][1] for k in range(n)) / len(rs)
                rec["marginal"] = entropy([r[key] for r in rs])  # the entropy with no relation of index and part
                ent.append(rec)
    for name, data in (("parts.csv", parts), ("entropy.csv", ent)):
        with (OUT / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    check = json.loads((OUT / "order_check.json").read_text())
    render = json.loads((OUT / "render_check.json").read_text()) if (OUT / "render_check.json").exists() else None
    md = ["# 線の並び順をそろえた (iii) の教師：部位の内訳と並びのそろい方", "",
          f"教師 v2_teacher_3000_final（3,000 枚、manifest と {sum(check['manifest_groups'].values())}/3,000 枚一致）。"
          f"線の部位は教師の最終の曲線上 16 点のうち、外形（前景マスクの輪郭）・各構成要素の輪郭（R_elem と同じ）から "
          f"{D:g} px 以内の点の割合が最大のもの、{FRAC} 未満ならその他。並べ替え前の順（現在の学習の順）は "
          f"contour_and_attn（学習データを作るときの並べ替え）で、学習データのキャッシュとの照合の最大誤差は "
          f"{check['base_match_max_error_px']:.1e} px。", ""]
    md += ["## 1. 部位の内訳（線の割合）", "", "| n | クラス | 外形 | 構成要素 | その他 | 構成要素の線のない画像 |", "|---|---|---|---|---|---|"]
    for p in parts:
        md.append(f"| {p['n']} | {p['class']} | {p['outline']:.1%} | {p['element']:.1%} | {p['other']:.1%} | {p['images_no_element']} |")
    md += ["", "## 2. 並びのそろい方", "",
           "線の番号ごとに、クラスの 500 枚での部位の分布のエントロピー（bit）を取り、番号で平均。小さいほど「何番目の線が何の部位か」がそろっている。"
           "「一致率」は、各番号で最も多い部位に当たる線の割合。「周辺」は番号を無視した部位の分布のエントロピー（番号と部位が無関係なときの値）。", ""]
    for level, title in (("part", "部位（外形・要素名・その他）"), ("category", "3 区分（外形・構成要素・その他）")):
        md += [f"### {title}", "", "| n | クラス | 周辺 | SVG の順 | 並べ替え前（今の学習） | 並べ替え後 | 一致率 前 → 後 |",
               "|---|---|---|---|---|---|---|"]
        for e in ent:
            if e["level"] == level:
                md.append(f"| {e['n']} | {e['class']} | {e['marginal']:.2f} | {e['svg']:.2f} | {e['base']:.2f} | {e['new']:.2f} | "
                          f"{e['base_mode_share']:.1%} → {e['new_mode_share']:.1%} |")
        for n in NS:
            es = [e for e in ent if e["level"] == level and e["n"] == n]
            md.append(f"| {n} | 平均 | {np.mean([e['marginal'] for e in es]):.2f} | {np.mean([e['svg'] for e in es]):.2f} | "
                      f"{np.mean([e['base'] for e in es]):.2f} | {np.mean([e['new'] for e in es]):.2f} | "
                      f"{np.mean([e['base_mode_share'] for e in es]):.1%} → {np.mean([e['new_mode_share'] for e in es]):.1%} |")
        md.append("")
    if render:
        md += ["## 3. 描画の一致", "", f"{render['samples']} 本の教師（3,000 枚 × n 3 通り）を、学習と同じ描画（224 px）で元の SVG と並べ替えた SVG から描いた："
               f"画素の差の最大 {render['max_abs_diff']:g}、一致しない教師 {render['not_equal']}。"
               f"線の集合（制御点）が同じ：{'はい' if render['same_points'] else 'いいえ'}。", ""]
        for r in render.get("differing", []):
            md.append(f"- {r['class']}/{r['file']} n = {r['n']}：差のある画素 {r['pixels']}、最大 {r['max']:g}"
                      f"（元の SVG を逆順に描いたときの最大 {r.get('original_reversed_max', float('nan')):g}、"
                      f"元をもう一度描いたときの最大 {r.get('original_again_max', float('nan')):g}）")
        md.append("")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def _render_one(job):
    import torch
    sys.path.insert(0, str(REPO / "SwiftSketch"))
    import utils.sketch_utils as su

    c, f = job
    out = []
    with np.load(SRC / c / f, allow_pickle=True) as a, np.load(DST / c / f, allow_pickle=True) as b:
        for n in NS:
            imgs, pts = [], []
            for z in (a, b):
                p, size = su.extract_control_points_from_svg(str(z[f"svg_{n}s"]))
                p = p * (CANVAS / size)
                img, _ = su.rander_image_from_points(p.unsqueeze(0), CANVAS, CANVAS)
                imgs.append(img[0].numpy())
                pts.append(p.numpy())
            same = sorted(map(tuple, pts[0].reshape(n, -1).tolist())) == sorted(map(tuple, pts[1].reshape(n, -1).tolist()))
            diff = np.abs(imgs[0] - imgs[1])
            rec = {"class": c, "file": f, "n": n, "max": float(diff.max()), "pixels": int((diff.max(axis=-1) > 0).sum()),
                   "same_points": same}
            if rec["max"] > 0:  # the original drawn again: is the renderer itself deterministic here?
                again, _ = su.rander_image_from_points(torch.tensor(pts[0]).unsqueeze(0), CANVAS, CANVAS)
                rec["original_again_max"] = float(np.abs(imgs[0] - again[0].numpy()).max())
                rec["original_reversed_max"] = float(np.abs(imgs[0] - su.rander_image_from_points(
                    torch.tensor(pts[0][::-1].copy()).unsqueeze(0), CANVAS, CANVAS)[0][0].numpy()).max())
            out.append(rec)
    return out


def check_render():
    from concurrent.futures import ProcessPoolExecutor
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rows = pw.rows_of(LIST)
    res = []
    with ProcessPoolExecutor(16) as ex:
        for i, r in enumerate(ex.map(_render_one, rows, chunksize=8)):
            res += r
            if i % 500 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    rec = {"samples": len(res), "max_abs_diff": max(r["max"] for r in res), "not_equal": sum(r["max"] > 0 for r in res),
           "same_points": all(r["same_points"] for r in res), "renderer": "utils.sketch_utils.rander_image_from_points "
           f"(diffvg), {CANVAS} px, CPU", "differing": [r for r in res if r["max"] > 0]}
    (OUT / "render_check.json").write_text(json.dumps(rec, indent=2))
    print(rec)
    return 0


def figure():
    from PIL import Image, ImageDraw, ImageFont

    rows = list(csv.DictReader((OUT / "strokes.csv").open()))
    by = defaultdict(list)
    for r in rows:
        by[(r["class"], r["file"], int(r["n"]))].append(r)
    picks = []
    for cls in pw.CLASSES:
        cands = [(c, f) for (c, f, n) in by if c == cls and n == 16]
        best = max(cands, key=lambda k: len({r["part"] for r in by[(k[0], k[1], 16)] if r["category"] == "element"}))
        picks.append(best)
    fpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font, small = ImageFont.truetype(fpath, 22, index=0), ImageFont.truetype(fpath, 16, index=0)
    cell, pad, head, foot = 330, 8, 44, 48
    cols = ["入力", "並べ替え前（今の学習の順）", "並べ替え後", "部位"]
    n = 16
    img = Image.new("RGB", (pad + 4 * (cell + pad), head + len(picks) * (cell + pad + foot)), "white")
    dr = ImageDraw.Draw(img)
    for j, t in enumerate(cols):
        dr.text((pad + j * (cell + pad), 8), t, fill="black", font=font)
    palette = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
               (227, 119, 194), (188, 189, 34), (23, 190, 207), (127, 127, 127)]

    def shade(k):  # index 0 dark red -> n-1 pale
        t = k / (n - 1)
        return (int(140 + 115 * t), int(0 + 215 * t), int(0 + 215 * t))

    for i, (c, f) in enumerate(picks):
        y = head + i * (cell + pad + foot)
        rs = sorted(by[(c, f, n)], key=lambda r: int(r["svg_index"]))
        with np.load(SRC / c / f, allow_pickle=True) as z:
            inp = Image.open(io.BytesIO(z["image"].item())).convert("RGB")
            pts, _ = pw.svg_points(str(z[f"svg_{n}s"]))
        curves = np.einsum("tk,nkd->ntd", pw._BASIS, pts)
        img.paste(inp.resize((cell, cell)), (pad, y))
        names = [p for p in dict.fromkeys(r["part"] for r in sorted(rs, key=lambda r: int(r["new_pos"])))]
        colour = {p: (palette[k % len(palette)] if p not in ("outline", "other") else
                      ((20, 20, 20) if p == "outline" else (185, 185, 185))) for k, p in enumerate(names)}
        for j, key in enumerate(("base_pos", "new_pos", None)):
            ov = Image.new("RGB", (SIZE, SIZE), "white")
            od = ImageDraw.Draw(ov)
            order = sorted(rs, key=lambda r: -int(r[key])) if key else rs  # the first index drawn last
            for r in order:
                s = int(r["svg_index"])
                col = shade(int(r[key])) if key else colour[r["part"]]
                od.line([tuple(p) for p in curves[s]], fill=col, width=5, joint="curve")
                if key:
                    m = curves[s][len(curves[s]) // 2]
                    od.text((m[0] + 3, m[1] - 10), str(int(r[key])), fill=(0, 0, 160), font=small)
            img.paste(ov.resize((cell, cell), Image.LANCZOS), (pad + (j + 1) * (cell + pad), y))
        seq = " → ".join(f"{p}×{sum(r['part'] == p for r in rs)}" for p in names)
        dr.text((pad, y + cell + 2), f"{c}/{Path(f).stem}  n = {n}  並べ替え後：{seq}", fill="black", font=small)
        dr.text((pad, y + cell + 22), "前・後：濃い赤 = 番号 0、薄いほど後ろ（数字は番号）。部位：黒 = 外形、灰 = その他、色 = 構成要素",
                fill=(90, 90, 90), font=small)
    path = OUT / "figure_order.png"
    img.save(path)
    print(path)
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    fn = {"build": build, "stats": stats, "figure": figure, "check_render": check_render}.get(cmd)
    if fn is None:
        raise SystemExit(__doc__)
    return fn()


if __name__ == "__main__":
    sys.exit(main())
