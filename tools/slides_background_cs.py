"""研究会のスライドの「研究背景 (2/2)」のゾウの段を、ControlSketch の出力で探す（GPU なし、既存の出力だけ）。

元：主表の ControlSketch（outputs/analysis/v2_kmeans_p4_eval_inputs/KM_n<n>_s<seed>.csv の run の final_svg.svg）、
評価画像の elephant 5 枚 × seed 0〜2、n = 32, 24, 16。F4 = outputs/analysis/v2_kmeans_p4_edge_prf.csv（sigma 4）。

絡まり（11/5 の turn 版 (a')_turn）
    ControlSketch の run は SAM 3 のマスクを持たない。そこで同じ画像・n・seed の V2 の run
    （outputs/main_v2）の SAM 3 のマスク（その run の segmentation_key のファイル）を使う。
    11/5 の作業 5 で CS を V2 のマスクで数えたのと同じ考え方。両者は input.png・mask.png が同じで、
    config の座標に関わる値も同じ（違うのは損失の重み・意味部位・出力先などだけ）ことを run ごとに確かめる。
    ControlSketch の svg_logs/svg_iter2000.svg（最適化の座標系）で、(a) r2 d = 6 かつ曲がりの合計 ≥ 3.0 rad の線の本数。

基準（画像を見る前に決めた）
    1. n = 32, 24, 16 のすべてで (a')_turn が 0 本
    2. 1 を満たす組を n = 16 の F4 の高い順に 3 組（同じ画像の別の seed も入りうる）

出力（outputs/slides_kenkyukai/background_cs/）
    all_rows.csv, candidates.csv, overview.png（15 組すべて）, candidates_sheet.png,
    overview/ と candidates/ に <画像>_s<seed>_in.png、<画像>_s<seed>_cs_n<n>.{png,svg}（前回と同じ形式）、
    sources.json, summary.json, README.md, background_cs.zip

Usage: python tools/slides_background_cs.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides_kenkyukai as mk  # noqa: E402
import tangle_common  # noqa: E402
from slides_background import MAIN, NS, SAMPLES, SEEDS, eval_rows, md5, write_csv  # noqa: E402
from slides_candidates_example import D_R2, TURN_TH  # noqa: E402
from tangle_common import load_instances, parse_svg, point_dists, sample_bezier, straddle  # noqa: E402

tangle_common.EXCLUSIVE = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/slides_kenkyukai/background_cs"
ANALYSIS = ROOT / "outputs/analysis"
TOP = 3
HEADERS = ["入力", "32 本", "24 本", "16 本"]
FRAME_FREE = {"cache_dir", "candidate_filter", "element_candidates", "element_source", "element_weight_root",
              "geo_anchor_weight", "geo_cov_weight", "geo_hold", "geo_pos_weight", "grad_log", "init_placement",
              "input_image", "noun_phrase_rules", "output_dir", "output_dir_target", "sam3_confidence_threshold",
              "sam3_python", "sds_loss_weight", "semantic_fallback", "semantic_parts", "wandb_name", "weight_source"}


def cs_rows(n, seed):
    return {r["sample_id"]: r for r in mk.rows_of(ANALYSIS / f"v2_kmeans_p4_eval_inputs/KM_n{n}_s{seed}.csv")}


def cs_f4():
    return {(r["condition"], r["sample_id"]): float(r["f_score"])
            for r in mk.rows_of(ANALYSIS / "v2_kmeans_p4_edge_prf.csv") if float(r["sigma"]) == 4.0}


def same_frame(cs_run, v2_run):
    for f in ("input.png", "mask.png"):
        if md5(cs_run / f) != md5(v2_run / f):
            raise SystemExit(f"{cs_run}: {f} differs from {v2_run}")
    a = np.load(cs_run / "config.npy", allow_pickle=True).item()
    b = np.load(v2_run / "config.npy", allow_pickle=True).item()
    diff = {k for k in set(a) | set(b) if str(a.get(k)) != str(b.get(k))} - FRAME_FREE
    if diff:
        raise SystemExit(f"{cs_run}: config differs from V2 in {sorted(diff)}")


def a_turn_cs(cs_run, v2_run, fg):
    meta = json.loads((v2_run / "meta.json").read_text(encoding="utf-8"))
    path = MAIN / "runs/_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz"
    real = tangle_common.glob
    tangle_common.glob = type("G", (), {"glob": staticmethod(lambda pattern: [str(path)])})
    try:
        insts = load_instances(path.parent, fg)
    finally:
        tangle_common.glob = real
    cp = parse_svg((cs_run / "svg_logs/svg_iter2000.svg").read_text())
    pts = sample_bezier(cp)
    flags, _ = straddle(insts, point_dists(insts, pts), D_R2)
    seg = np.diff(pts, axis=1)
    ang = np.arctan2(seg[..., 1], seg[..., 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(ang, axis=1)))).sum(axis=1)
    return int((flags & (turn >= TURN_TH)).sum()), int(flags.sum()), len(cp), path.name


def render(d, stem, runs_n, sources=None, prefix=""):
    mk.input_png(runs_n[16] / "input.png", d / f"{stem}_in.png")
    if sources is not None:
        sources.append({"file": f"{prefix}{stem}_in.png", "source": mk.rel(runs_n[16] / "input.png")})
    for n in NS:
        svg = runs_n[n] / "final_svg.svg"
        mk.svg_png(svg.read_text(), d / f"{stem}_cs_n{n}.png", d / f"{stem}_cs_n{n}.svg", f"{stem} cs n{n}")
        if sources is not None:
            sources.append({"file": f"{prefix}{stem}_cs_n{n}.png", "source": mk.rel(svg)})
    return [d / f"{stem}_in.png"] + [d / f"{stem}_cs_n{n}.png" for n in NS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cs = {(n, s): cs_rows(n, s) for n in NS for s in SEEDS}
    v2 = {(n, s): eval_rows(n, s) for n in NS for s in SEEDS}
    f4 = cs_f4()
    images = sorted((k for k, r in cs[(16, 0)].items() if r["class_name"] == "elephant"),
                    key=lambda x: int(x.rsplit("_", 1)[1]))
    if len(images) != 5:
        raise SystemExit(images)
    rows, runs = [], {}
    for i in images:
        fg = np.load(SAMPLES / "elephant" / f"{i}.npz", allow_pickle=True)["mask"]
        for s in SEEDS:
            row = {"image": i, "class": "elephant", "seed": s}
            for n in NS:
                run = Path(cs[(n, s)][i]["sketch_image"]).parent
                vrun = Path(v2[(n, s)][i]["sketch_image"]).parent
                same_frame(run, vrun)
                runs[(i, s, n)] = run
                a_turn, a_r2, strokes, masks = a_turn_cs(run, vrun, fg)
                if strokes != n:
                    raise SystemExit(f"{run}: {strokes} strokes")
                row.update({f"a_turn_n{n}": a_turn, f"a_r2_n{n}": a_r2,
                            f"F4_n{n}": round(f4[(f"KM_n{n}_s{s}", i)], 4), f"masks_n{n}": masks})
            if len({md5(runs[(i, s, n)] / "input.png") for n in NS}) != 1:
                raise SystemExit(f"{i} s{s}: input.png differs between n")
            row["turn0_all"] = int(all(row[f"a_turn_n{n}"] == 0 for n in NS))
            rows.append(row)
    picks = sorted((r for r in rows if r["turn0_all"]), key=lambda r: (-r["F4_n16"], r["image"], r["seed"]))[:TOP]
    for r in rows:
        r["picked"] = int(r in picks)
        r["rank"] = picks.index(r) + 1 if r in picks else ""
    write_csv(OUT / "all_rows.csv", rows)
    write_csv(OUT / "candidates.csv", picks)

    d = OUT / "overview"
    d.mkdir(parents=True, exist_ok=True)
    sheet_rows = []
    for r in rows:
        i, s = r["image"], r["seed"]
        paths = render(d, f"{i}_s{s}", {n: runs[(i, s, n)] for n in NS})
        sheet_rows.append((f"{i}\nseed {s}\n絡まり {r['a_turn_n32']}/{r['a_turn_n24']}/{r['a_turn_n16']}"
                           f"\nF4(16) {r['F4_n16']:.3f}" + (f"\n候補 {r['rank']}" if r["picked"] else ""), paths))
    mk.sheet(sheet_rows, HEADERS, OUT / "overview.png", label_w=300)

    d = OUT / "candidates"
    d.mkdir(parents=True, exist_ok=True)
    sources, cand_rows = [], []
    for r in picks:
        i, s = r["image"], r["seed"]
        paths = render(d, f"{i}_s{s}", {n: runs[(i, s, n)] for n in NS}, sources, "candidates/")
        cand_rows.append((f"{r['rank']}. {i}\nseed {s}\nF4(16) {r['F4_n16']:.3f}", paths))
    if cand_rows:
        mk.sheet(cand_rows, HEADERS, OUT / "candidates_sheet.png", label_w=300)
    summary = {"pairs": len(rows), "turn0_all": sum(r["turn0_all"] for r in rows),
               "picked": [f"{r['image']} s{r['seed']} F4 {r['F4_n16']}" for r in picks]}
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
