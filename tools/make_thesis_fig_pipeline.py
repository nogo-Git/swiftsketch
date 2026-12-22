#!/usr/bin/env python3
"""卒論 3.2 節の提案手法（V2）の流れ図。

上の段：1 入力画像とクラス名 → 2 構成要素の名称（クラスごとの表）→ 3 SAM 3 による構成要素の領域
        → 4 外形と構成要素の輪郭（外形から 4 px 以内として初期配置から除いた区間は破線）
下の段：5 本数の配分 → 6 初期配置 → 7 最適化（SDS 損失 ＋ 幾何損失）→ 8 最適化後のスケッチ

主表の V2・n = 16・乱数 0 の run の既存の出力だけを読む（GPU なし）。
- 構成要素の領域：意味のキャッシュのマスク（masks_<segmentation_key>.npz）を前景マスクと掛けたもの
  （semantic_init.build_semantic_initial_points と同じ）
- 輪郭・除いた区間・本数：build_semantic_initial_points を run と同じ設定で呼び直して再現し，
  meta.json の effective_parts の本数と一致すること，svg_iter0.svg の各線の始点が再現した始点に
  対応すること（1 回の更新ぶんの 1.2 px 以内）を確かめる。合わなければ止まる
- 初期配置：svg_logs/svg_iter0.svg（第 4 章の図 2 と同じ。再配置した run なら元の座標系へ変換する）
- 参照輪郭：外形と構成要素の輪郭（除く前）。キャッシュの参照（reference_<reference_key>.npz の
  edge_mask）と重なることを確かめて，その割合を記録する
- 深度画像：run の depth_condition.png，キャプション：config.npy の caption
- 最適化後：final_svg.svg

使い方:
    python tools/make_thesis_fig_pipeline.py paper/configs/thesis_fig_pipeline.yaml
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "paper" / "scripts"))
sys.path.insert(0, str(REPO / "ControlSketch"))
from check_main_v2 import paths_of  # noqa: E402
from make_qualitative_v3 import MM, SVG_NS, XLINK_NS, esc, export, load_sketch_svg  # noqa: E402
from make_thesis_fig_init import load_config, path_d, to_original  # noqa: E402

import semantic_init  # noqa: E402
import object_sketching_table_uniform as table_uniform  # noqa: E402  (allocate_elements を V2 のものに差し替える)

table_uniform.set_zero_order("interior")


# ---------------------------------------------------------------- data
def reproduce(cfg: dict, run: Path, meta: dict) -> dict:
    cache = Path(cfg["cache"].format(root=cfg["root"])) / meta["cache_hash"]
    with np.load(cache / f"masks_{meta['segmentation_key']}.npz", allow_pickle=False) as a:
        cached = {str(nm): a[f"mask_{i:04d}"].astype(np.uint8) for i, nm in enumerate(a["names"].tolist())}
    fg = (np.asarray(Image.open(run / "mask.png").convert("L")) > 127).astype(np.uint8)
    names = [p["name"] for p in meta["effective_parts"] if p["name"] != "outline"]
    k = len(names)
    res = semantic_init.build_semantic_initial_points(
        fg, meta["n"], cfg["canvas"], cfg["canvas"], ",".join(["outline"] + names),
        ",".join(["outline=1.0"] + [f"{nm}={1.0 / k:.8f}" for nm in names]),
        part_masks={nm: cached[nm] for nm in names}, min_perimeter=cfg["min_perimeter"],
        outline_overlap_tolerance=cfg["outline_overlap_tolerance"], return_metadata=True,
        return_analysis_contours=True, outline_budget_ratio=cfg["outline_budget_ratio"],
        instance_floor="per_element", weight_threshold=0.05,
    )
    points, _, sampled_parts, part_binary, kept = res
    counts = {p["name"]: sampled_parts.count(p["name"]) for p in meta["effective_parts"]}
    expected = {p["name"]: p["n_strokes"] for p in meta["effective_parts"]}
    if counts != expected or len(sampled_parts) != meta["n"]:
        raise ValueError(f"本数が meta.json と一致しない: {counts} != {expected}")

    # 除く前の輪郭と，外形から tol 以内の区間
    dist = semantic_init._make_outline_distance_map(fg)
    tol = cfg["outline_overlap_tolerance"]
    full, excluded = {}, {}
    for part in ["outline"] + names:
        contours = semantic_init._find_contours(part_binary[part], cfg["min_perimeter"])
        full[part] = contours
        if part == "outline":
            # 外形から 4 px 以内の判定（_make_outline_distance_map）と参照輪郭は，前景マスクの
            # 穴（脚の間など）の縁も外形として扱う。図の外形にはそれも描く
            import cv2
            cs, _ = cv2.findContours(part_binary[part].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            full["outline"] = [c.reshape(-1, 2).astype(np.float32) for c in cs
                               if semantic_init._contour_perimeter(c.reshape(-1, 2).astype(np.float32))
                               >= cfg["min_perimeter"]]
            continue
        runs = []
        for c in contours:
            r = np.clip(np.round(c).astype(int), 0, cfg["canvas"] - 1)
            near = dist[r[:, 1], r[:, 0]] <= tol
            runs += _runs(c, near)
        excluded[part] = runs
    return {"fg": fg, "names": names, "masks": part_binary, "points": points, "parts": sampled_parts,
            "kept": kept, "full": full, "excluded": excluded, "counts": counts}


def _runs(c: np.ndarray, flag: np.ndarray) -> list[np.ndarray]:
    """閉曲線 c のうち flag が真の点の連なり（両端に隣の点を 1 つずつ足す）。"""
    n = len(c)
    if flag.all():
        return [np.vstack([c, c[:1]])]
    if not flag.any():
        return []
    start = int(np.argmin(flag))  # 偽の点から回し始める
    order = [(start + i) % n for i in range(n)]
    out, cur = [], []
    for i in order:
        if flag[i]:
            if not cur:
                cur.append((i - 1) % n)
            cur.append(i)
        elif cur:
            cur.append(i)
            out.append(c[cur])
            cur = []
    if cur:
        cur.append(order[0])
        out.append(c[cur])
    return out


def _near_share(contours: dict, edge: np.ndarray, tol: float, canvas: int) -> float:
    """輪郭の点のうち，edge（2 値の画像）から tol px 以内にある割合。"""
    from scipy.ndimage import distance_transform_edt
    d = distance_transform_edt(~edge)
    pts = np.vstack([c for cs in contours.values() for c in cs])
    r = np.clip(np.round(pts).astype(int), 0, canvas - 1)
    return float((d[r[:, 1], r[:, 0]] <= tol).mean())


def _warp(im: np.ndarray, ax: float, bx: float, ay: float, by: float, canvas: int, interp: str) -> np.ndarray:
    """ラスタを x' = ax x + bx，y' = ay y + by で写す（画素の中心が整数の座標。輪郭の点と同じ）。"""
    import cv2
    m = np.array([[ax, 0.0, bx], [0.0, ay, by]], dtype=np.float64)
    flag = cv2.INTER_NEAREST if interp == "nearest" else cv2.INTER_LINEAR
    return cv2.warpAffine(np.ascontiguousarray(im), m, (canvas, canvas), flags=flag, borderValue=0)


def data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------- drawing helpers
class Fig:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.out: list[str] = []
        self.font = cfg["font_family"]
        self.mfont = cfg["math_font"]
        self.fs = cfg["font_size_pt"]
        self.sfs = cfg["small_font_pt"]

    def text(self, x, y, s, size=None, anchor="middle", color="black", weight=None, font=None, italic=False):
        w = f' font-weight="{weight}"' if weight else ""
        it = ' font-style="italic"' if italic else ""
        self.out.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="{font or self.font}" '
                        f'font-size="{size or self.fs}" fill="{color}" text-anchor="{anchor}"{w}{it}>{esc(s)}</text>')

    def n_eq(self, x, y, n, size=None, anchor_x="center"):
        """斜体の n と「= 16」（第 4 章の図と同じ組み方）。x は全体の中央。"""
        fs = size or self.fs
        self.out.append(f'<text x="{x - 0.95 * fs:.3f}" y="{y:.3f}" font-family="{self.mfont}" font-size="{fs}" '
                        f'text-anchor="end" font-style="italic">n</text>')
        self.out.append(f'<text x="{x - 0.7 * fs:.3f}" y="{y:.3f}" font-family="{self.mfont}" font-size="{fs}" '
                        f'text-anchor="start">= {n}</text>')

    def rect(self, x, y, w, h, stroke="#b0b0b0", sw=0.3, fill="none", rx=0.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{rx}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def arrow(self, pts, sw=0.6, head=3.2):
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        v = np.array([x1 - x0, y1 - y0], float)
        v /= np.linalg.norm(v)
        nv = np.array([-v[1], v[0]])
        tip = np.array([x1, y1])
        base = tip - v * head
        line = [*pts[:-1], tuple(base)]
        self.out.append('<polyline points="' + " ".join(f"{x:.3f},{y:.3f}" for x, y in line) +
                        f'" fill="none" stroke="black" stroke-width="{sw}"/>')
        a, b = base + nv * head * 0.45, base - nv * head * 0.45
        self.out.append(f'<polygon points="{tip[0]:.3f},{tip[1]:.3f} {a[0]:.3f},{a[1]:.3f} {b[0]:.3f},{b[1]:.3f}" '
                        f'fill="black"/>')

    def canvas(self, x, y, size, inner, viewbox, border=True):
        self.out.append(f'<svg x="{x:.3f}" y="{y:.3f}" width="{size:.3f}" height="{size:.3f}" viewBox="{viewbox}" '
                        f'preserveAspectRatio="xMidYMid slice" overflow="hidden">{inner}</svg>')
        if border:
            self.rect(x + 0.15, y + 0.15, size - 0.3, size - 0.3)


def polyline(c: np.ndarray, color: str, width: float, dash: str | None = None, closed=False) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in c)
    tag = "polygon" if closed else "polyline"
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<{tag} points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{d}/>')


def stroke_path(p: np.ndarray, color: str) -> str:
    return (f'<path d="{path_d(p)}" stroke-width="5.0" fill="none" stroke="{color}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


# ---------------------------------------------------------------- figure
def build(cfg: dict) -> tuple[str, list[str]]:
    root = cfg["root"]
    fmt = dict(root=root, image=cfg.get("image", ""), cls=cfg.get("class_name", ""), n=cfg.get("n", 16))
    run = Path(cfg["run"].format(**fmt))
    meta = json.loads((run / "meta.json").read_text())
    conf = load_config(run)
    data = reproduce(cfg, run, meta)
    canvas = cfg["canvas"]
    log: list[str] = [f"run\t{run}"]

    # ---- 照合（最適化の座標系。マスク・キャッシュ・svg_iter0 はこの座標系で保存されている）
    n = meta["n"]
    p0_opt = paths_of(run / "svg_logs" / "svg_iter0.svg")
    if len(p0_opt) != n:
        raise ValueError("svg_iter0 の線の数が n と違う")
    starts = np.array([p[0] for p in p0_opt])
    gap = np.linalg.norm(starts - data["points"][: len(starts)], axis=1)
    if gap.max() > 1.2:
        raise ValueError(f"svg_iter0 の始点が再現した始点と合わない（最大 {gap.max():.2f} px）")
    log.append(f"[最適化の座標系] svg_iter0 の始点と再現した始点のずれ: 最大 {gap.max():.3f} px"
               f"（{n} 本，番号順に対応）")
    cache = Path(cfg["cache"].format(root=root)) / meta["cache_hash"]
    with np.load(cache / f"reference_{meta['reference_key']}.npz", allow_pickle=True) as a:
        edge = a["edge_mask"].astype(bool)
    from scipy.ndimage import distance_transform_edt
    share = _near_share(data["full"], edge, 1.5, canvas)
    log.append(f"[最適化の座標系] 参照輪郭（除く前の輪郭）の点のうち，キャッシュの参照 edge_mask から 1.5 px 以内: {share:.3f}")

    # ---- 元の座標系へ（第 4 章の図 2 と同じ変換。再配置していない run はそのまま）
    reframed = "scale_w" in conf
    p0 = to_original(p0_opt, conf, canvas)
    depth = Image.open(run / "depth_condition.png").convert("RGB")
    if reframed:
        ax, ay = 1.0 / conf["scale_w"], 1.0 / conf["scale_h"]
        bx = conf["original_center_x"] * canvas - canvas / 2 * ax
        by = conf["original_center_y"] * canvas - canvas / 2 * ay
        log.append(f"再配置あり: x' = {ax:.5f} x + {bx:.3f}，y' = {ay:.5f} y + {by:.3f}"
                   f"（config.npy の scale_w・scale_h・original_center_x・original_center_y）")
        pt = lambda c: np.column_stack([c[:, 0] * ax + bx, c[:, 1] * ay + by]).astype(np.float32)  # noqa: E731
        warp = lambda im, interp: _warp(im, ax, bx, ay, by, canvas, interp)  # noqa: E731
        data["full"] = {k: [pt(c) for c in v] for k, v in data["full"].items()}
        data["excluded"] = {k: [pt(c) for c in v] for k, v in data["excluded"].items()}
        data["kept"] = {k: [{**it, "points": pt(it["points"])} for it in v] for k, v in data["kept"].items()}
        data["points"] = pt(np.asarray(data["points"]))
        data["masks"] = {k: warp(v, "nearest") for k, v in data["masks"].items()}
        fg_opt = data["fg"]
        data["fg"] = warp(fg_opt, "nearest")
        depth = Image.fromarray(warp(np.asarray(depth), "linear"))
        edge_orig = warp(edge.astype(np.uint8), "nearest") > 0
        # 照合（元の座標系）
        starts_o = np.array([p[0] for p in p0])
        gap_o = np.linalg.norm(starts_o - data["points"][: len(starts_o)], axis=1)
        if gap_o.max() > 1.2 * max(ax, ay):
            raise ValueError(f"変換後の始点が合わない（最大 {gap_o.max():.2f} px）")
        log.append(f"[元の座標系] 変換した svg_iter0 の始点と変換した再現の始点のずれ: 最大 {gap_o.max():.3f} px"
                   f"（拡大率 {max(ax, ay):.3f} 倍の 1 回目の更新ぶん）")
        share_o = _near_share(data["full"], edge_orig, 1.5 * max(ax, ay) + 0.5, canvas)
        log.append(f"[元の座標系] 変換した参照輪郭の点のうち，変換した edge_mask から {1.5 * max(ax, ay) + 0.5:.2f} px 以内: {share_o:.3f}")
        cls = meta["class"]
        orig = np.load(Path(root) / "SDXL_samples" / cls / f"{meta['image_id']}.npz", allow_pickle=True)["mask"] > 0
        if orig.shape == data["fg"].shape:
            iou = float((orig & (data["fg"] > 0)).sum() / (orig | (data["fg"] > 0)).sum())
            iou0 = float((orig & (fg_opt > 0)).sum() / (orig | (fg_opt > 0)).sum())
            log.append(f"[元の座標系] 変換した前景マスクと元画像の前景マスク（SDXL_samples の npz）の IoU: {iou:.3f}"
                       f"（変換する前は {iou0:.3f}）")
    else:
        log.append("再配置なし（config.npy に scale_w がない）: 座標の変換はしない")
    p1 = to_original(paths_of(run / "svg_logs" / f"svg_iter{meta['num_iter']}.svg"), conf, canvas)
    final = paths_of(run / "final_svg.svg")
    err = max(min((np.abs(a - b).max() if a.shape == b.shape else np.inf) for b in final) for a in p1)
    if len(p1) != len(final) or err > 0.01:
        raise ValueError(f"svg_iter{meta['num_iter']} を変換しても final_svg と一致しない（{err}）")
    log.append(f"[元の座標系] 変換した svg_iter{meta['num_iter']} と final_svg.svg の制御点のずれ: 最大 {err:.5f} px")

    # 切り出し（前景の外接矩形を正方形に広げる）
    ys, xs = np.nonzero(data["fg"])
    m = cfg["crop_margin_px"]
    x0, x1, y0, y1 = xs.min() - m, xs.max() + m, ys.min() - m, ys.max() + m
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    vb = f"{cx - side / 2:.1f} {cy - side / 2:.1f} {side:.1f} {side:.1f}"
    log.append(f"切り出し（viewBox）: {vb}")

    inp = Image.open(run / "input.png").convert("RGB")
    inp_uri = data_uri(inp)
    img = (f'<rect x="-512" y="-512" width="1536" height="1536" fill="white"/>'
           f'<image x="0" y="0" width="{canvas}" height="{canvas}" xlink:href="{inp_uri}" preserveAspectRatio="none"')
    log.append(f"入力画像\t{run / 'input.png'}")

    # 表 v2
    table = json.loads(Path(cfg["table"].format(**fmt)).read_text())
    table_names = [nm for nm, e in table["elements"].items() if e.get("include")]
    detected = set(data["names"])
    undetected = [nm for nm in table_names if nm not in detected]
    if set(data["names"]) - set(table_names):
        raise ValueError("表にない要素が run にある")
    # 色：config の colors にあればそれ，なければ palette を表の並びで割り当てる
    palette = cfg.get("palette") or []
    colors = dict(cfg.get("colors") or {})
    for i, nm in enumerate(nm for nm in table_names if nm not in colors):
        colors[nm] = palette[i % len(palette)]
    # 表にあって run にない要素の理由：SAM 3 で検出されない（sam_dropped_parts）か，
    # マスクが別の要素と重なって重複として除かれた（duplicates_removed）か
    dup = {d["removed"]: d["kept"] for d in meta.get("duplicates_removed", [])}
    not_found = [nm for nm in undetected if nm in meta["sam_dropped_parts"]]
    duplicated = [nm for nm in undetected if nm in dup]
    if set(undetected) != set(not_found) | set(duplicated):
        raise ValueError(f"run にない要素の理由が分からない: {undetected}")
    log.append(f"表 v2 の要素（include）: {table_names}；SAM 3 で検出されず: {not_found}"
               f"（meta.json の sam_dropped_parts: {meta['sam_dropped_parts']}）；重複として除かれた: "
               f"{[(nm, dup[nm]) for nm in duplicated]}（meta.json の duplicates_removed）")
    notes3 = []
    if not_found:
        if len(not_found) > 2:
            notes3.append("・".join(not_found[:2]) + "・\n" + "・".join(not_found[2:]) + " は検出されず")
        elif len(not_found) == 2:
            notes3.append("・".join(not_found) + " は\n検出されず")
        else:
            notes3.append(f"{not_found[0]} は検出されず")
    if duplicated:
        notes3.append("・".join(f"{nm} は {dup[nm]} と重複" for nm in duplicated))

    # ---- レイアウト
    f = Fig(cfg)
    P, A, B = cfg["panel_mm"] * MM, cfg["arrow_mm"] * MM, cfg["opt_block_mm"] * MM
    fs, sfs = cfg["font_size_pt"], cfg["small_font_pt"]
    L = fs * 1.35 + sfs * 1.35 * 2 + 2.0  # 見出し（1 行 ＋ 小さい字で 2 行まで）
    row1_w = 4 * P + 3 * A
    row2_w = 3 * P + B + 3 * A
    W = max(row1_w, row2_w)
    r1x = (W - row1_w) / 2
    r2x = (W - row2_w) / 2
    y1 = 0.0
    y2 = P + L + cfg["row_gap_mm"] * MM
    H = y2 + P + L
    f.out.append(f'<rect x="0" y="0" width="{W:.3f}" height="{H:.3f}" fill="white"/>')

    def label(x, w, y, line1, line2=None, color2="black"):
        f.text(x + w / 2, y + P + fs * 1.2, line1)
        for k, ln in enumerate((line2 or "").split("\n")[:2]):
            if ln:
                f.text(x + w / 2, y + P + fs * 1.2 + sfs * 1.35 * (k + 1), ln, size=sfs, color=color2)

    xs1 = [r1x + i * (P + A) for i in range(4)]
    # 1 入力画像
    f.canvas(xs1[0], y1, P, img + "/>", vb)
    label(xs1[0], P, y1, "1　入力画像", f"クラス名：{cfg['class_name']}")

    # 2 構成要素の名称（表）
    x = xs1[1]
    f.rect(x + 0.15, y1 + 0.15, P - 0.3, P - 0.3)
    f.text(x + P / 2, y1 + fs * 1.45, f"{cfg['class_name']} の表", size=fs)
    col = [table_names[: (len(table_names) + 1) // 2], table_names[(len(table_names) + 1) // 2:]]
    lh = min(sfs * 1.55, (P - fs * 1.45 - 9.0) / max(len(col[0]), 1))
    for ci, names in enumerate(col):
        for ri, nm in enumerate(names):
            tx = x + 4.0 + ci * (P / 2)
            ty = y1 + fs * 1.45 + 5.0 + ri * lh + lh * 0.6
            f.rect(tx, ty - sfs * 0.72, sfs * 0.8, sfs * 0.8, stroke="none", sw=0, fill=colors[nm])
            f.text(tx + sfs * 1.15, ty, nm, size=sfs, anchor="start")
    label(x, P, y1, "2　構成要素の名称", "クラスごとの表から")

    # 3 SAM 3 の領域
    base = np.asarray(inp.convert("L"), dtype=np.float32)
    base = 255 - (255 - base) * 0.35  # 薄くする
    rgb = np.stack([base] * 3, axis=-1)
    order = sorted(data["names"], key=lambda nm: -int(data["masks"][nm].sum()))
    for nm in order:
        mk = data["masks"][nm] > 0
        ra = float(cfg.get("region_alpha", 0.65))  # 領域の色の濃さ（既定は従来の 0.65）
        rgb[mk] = rgb[mk] * (1 - ra) + np.array(hex_rgb(colors[nm]), np.float32) * ra
    seg = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    inner3 = (f'<image x="0" y="0" width="{canvas}" height="{canvas}" '
              f'xlink:href="{data_uri(seg)}" preserveAspectRatio="none"/>')
    if cfg.get("region_edge_color"):  # 領域の境界線（同じ色で塗るときに領域を区別する。既定はなし）
        for nm in data["names"]:
            for c in data["full"][nm]:
                inner3 += polyline(c, cfg["region_edge_color"], cfg["contour_width_px"] * 0.6, closed=True)
    f.canvas(xs1[2], y1, P, inner3, vb)
    label(xs1[2], P, y1, "3　SAM 3 による領域", "\n".join(notes3) if notes3 else None)
    for nm in data["names"]:
        log.append(f"領域\t{nm}\t{int(data['masks'][nm].sum())} 画素（前景と掛けた後）")

    # 4 外形と構成要素の輪郭
    cw = cfg["contour_width_px"]
    inner = f'<rect x="-512" y="-512" width="1536" height="1536" fill="white"/>'
    for c in data["full"]["outline"]:
        inner += polyline(c, "#9a9a9a", cw * 0.7, closed=True)
    dash = f"{cw * 1.5:.1f} {cw * 1.5:.1f}"
    for nm in data["names"]:
        for c in data["excluded"][nm]:
            inner += polyline(c, colors[nm], cw * 0.9, dash=dash)
    for nm in data["names"]:
        for it in data["kept"].get(nm, []):
            inner += polyline(it["points"], colors[nm], cw * 1.3, closed=it["closed"])
    f.canvas(xs1[3], y1, P, inner, vb)
    label(xs1[3], P, y1, "4　外形と構成要素の輪郭", "破線：外形から 4 px 以内（除く）")
    for nm in data["names"]:
        kept_len = sum(semantic_init._polyline_length(it["points"], closed=it["closed"]) for it in data["kept"].get(nm, []))
        full_len = sum(semantic_init._polyline_length(c, closed=True) for c in data["full"][nm])
        log.append(f"輪郭\t{nm}\t除く前 {full_len:.0f} px\t初期配置に使う {kept_len:.0f} px"
                   f"（{len(data['kept'].get(nm, []))} 区間）")

    # 上の段のあいだの矢印
    for i in range(3):
        ym = y1 + P / 2
        f.arrow([(xs1[i] + P + 0.8, ym), (xs1[i + 1] - 0.8, ym)])

    xs2 = [r2x, r2x + P + A, r2x + 2 * (P + A), r2x + 2 * (P + A) + B + A]
    # 4 → 5（折れ線）
    ym = y2 - cfg["row_gap_mm"] * MM * 0.5
    f.arrow([(xs1[3] + P / 2, y1 + P + L - 1.0), (xs1[3] + P / 2, ym), (xs2[0] + P / 2, ym), (xs2[0] + P / 2, y2 - 0.8)])

    # 5 本数の配分
    x = xs2[0]
    f.rect(x + 0.15, y2 + 0.15, P - 0.3, P - 0.3)
    counts = data["counts"]
    n = meta["n"]
    f.n_eq(x + P / 2, y2 + fs * 1.4, n, size=fs)
    seq = [p for p in ["outline"] + data["names"] for _ in range(counts[p])]
    cell = (P - 8.0) / n
    for i, p in enumerate(seq):
        f.rect(x + 4.0 + i * cell + 0.2, y2 + fs * 1.4 + 3.0, cell - 0.4, cell * 1.6, stroke="none", sw=0,
               fill=colors.get(p, "black") if p != "outline" else "black")
    ty = y2 + fs * 1.4 + 3.0 + cell * 1.6 + sfs * 1.35
    f.text(x + 4.0, ty, "外形", size=sfs, anchor="start")
    f.text(x + P - 4.0, ty, f"{counts['outline']} 本", size=sfs, anchor="end")
    items = data["names"] + undetected
    half = (len(items) + 1) // 2
    lh = min(sfs * 1.32, (y2 + P - 3.0 - (ty + 2.0)) / max(half, 1))
    for i, nm in enumerate(items):
        cx_ = x + 3.0 + (i // half) * (P / 2 - 0.5)
        cy_ = ty + 2.0 + (i % half + 1) * lh
        gone = nm in undetected
        color = cfg["undetected_color"] if gone else colors[nm]
        f.rect(cx_, cy_ - sfs * 0.72, sfs * 0.8, sfs * 0.8, stroke="none", sw=0, fill=color)
        val = "－" if gone else f"{counts[nm]}"
        zero = (not gone) and counts[nm] == 0
        f.text(cx_ + sfs * 1.05, cy_, nm, size=sfs * 0.9, anchor="start", color="#888888" if gone else "black")
        f.text(cx_ + P / 2 - 4.0, cy_, val, size=sfs * 0.9, anchor="end",
               color="#888888" if gone else (cfg.get("zero_color", "#d62728") if zero else "black"), weight="bold" if zero else None)
    zero_names = [nm for nm in data["names"] if counts[nm] == 0]
    note = f"外形 {counts['outline']} 本・構成要素 {n - counts['outline']} 本"
    label(x, P, y2, "5　本数の配分", note)
    log.append(f"配分（meta.json の effective_parts と一致）: {counts}；0 本: {zero_names or 'なし'}")

    # 6 初期配置
    inner = img + f' opacity="{cfg["underlay_opacity"]}"/>'
    for p, part in zip(p0, data["parts"]):
        inner += stroke_path(p, "black" if part == "outline" else colors[part])
    f.canvas(xs2[1], y2, P, inner, vb)
    label(xs2[1], P, y2, "6　初期配置", "輪郭上の始点から置いた線")
    log.append(f"初期配置\t{run / 'svg_logs' / 'svg_iter0.svg'}")

    # 7 最適化（上：SDS 損失，下：幾何損失。左にサムネイル，右に説明）
    x = xs2[2]
    f.rect(x, y2, B, P, stroke="black", sw=0.5, rx=2.0)
    pad = 2.2
    bh = (P - 3 * pad) / 2
    th = bh - 2 * 1.6
    tfs = sfs * 0.9
    caption = conf.get("caption", "")
    words = caption.split()
    cut = max(1, len(words) // 2 - 1)
    for i in range(2):
        by = y2 + pad + i * (bh + pad)
        f.rect(x + pad, by, B - 2 * pad, bh, stroke="#606060", sw=0.4, rx=1.2)
        tx, ty0 = x + pad + 1.6 + th + 3.0, by + fs * 1.15
        if i == 0:
            f.canvas(x + pad + 1.6, by + 1.6, th, f'<image x="0" y="0" width="{canvas}" height="{canvas}" '
                     f'xlink:href="{data_uri(depth)}" preserveAspectRatio="none"/>', vb, border=False)
            f.text(tx, ty0, "SDS 損失", anchor="start")
            f.text(tx, ty0 + tfs * 1.35, "深度条件付き ControlNet", size=tfs, anchor="start")
            f.text(tx, ty0 + tfs * 2.55, "キャプション：“" + " ".join(words[:cut]), size=tfs, anchor="start")
            f.text(tx, ty0 + tfs * 3.7, " ".join(words[cut:]) + "”", size=tfs, anchor="start")
        else:
            inner = f'<rect x="-512" y="-512" width="1536" height="1536" fill="white"/>'
            for nm in ["outline"] + data["names"]:
                for c in data["full"][nm]:
                    inner += polyline(c, "black" if nm == "outline" else colors[nm], cw * 1.3, closed=True)
            f.canvas(x + pad + 1.6, by + 1.6, th, inner, vb, border=False)
            f.text(tx, ty0, "幾何損失（位置項 ＋ 被覆項）", anchor="start")
            f.text(tx, ty0 + tfs * 1.35, "参照輪郭：外形と構成要素の", size=tfs, anchor="start")
            f.text(tx, ty0 + tfs * 2.5, "輪郭（初期配置で除く前）", size=tfs, anchor="start")
    label(x, B, y2, f"7　最適化（{meta['num_iter']:,} 回）", "SDS 損失と幾何損失を併用")
    log.append(f"深度画像\t{run / 'depth_condition.png'}")
    log.append(f"キャプション（config.npy）\t{caption}")
    log.append(f"最適化の回数（meta.json）: {meta['num_iter']}")
    if meta["class"] != cfg["class_name"]:
        raise ValueError("class_name が run と違う")

    # 8 最適化後
    body, _ = load_sketch_svg(run / "final_svg.svg", "fin_")
    f.canvas(xs2[3], y2, P, f'<rect x="-512" y="-512" width="1536" height="1536" fill="white"/><g>{body}</g>', vb)
    label(xs2[3], P, y2, "8　最適化後のスケッチ", None)
    log.append(f"最適化後\t{run / 'final_svg.svg'}")

    for a_, b_ in ((xs2[0] + P, xs2[1]), (xs2[1] + P, xs2[2]), (xs2[2] + B, xs2[3])):
        f.arrow([(a_ + 0.8, y2 + P / 2), (b_ - 0.8, y2 + P / 2)])

    svg = (f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{W:.3f}pt" height="{H:.3f}pt" '
           f'viewBox="0 0 {W:.3f} {H:.3f}">' + "\n".join(f.out) + "</svg>")
    log.append(f"図の大きさ: {W / MM:.1f} × {H / MM:.1f} mm")
    return svg, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", help="config の output を上書き（試し描き用）")
    ap.add_argument("--image", help="画像名（例 horse_8）。config の image を上書き")
    ap.add_argument("--n", type=int, help="ストローク数。config の n を上書き")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.image:
        cfg["image"] = args.image
        cfg["class_name"] = args.image.rsplit("_", 1)[0]
    if args.n:
        cfg["n"] = args.n
    if "{" in cfg["output"]:
        cfg["output"] = cfg["output"].format(image=cfg.get("image", ""), n=cfg.get("n", 16))
    svg, log = build(cfg)
    out = Path(args.out or cfg["output"])
    if out.exists():
        raise FileExistsError(f"既存の出力は上書きしない: {out}")
    export(svg, out, cfg.get("png_dpi", 200))
    out.with_name(out.stem + "_sources.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
