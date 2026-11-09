"""Teacher-expansion sketches made on GPUs outside the approved pool (no GPU).

The approved pool is ControlSketch/output_v2_logs/dist/gpu_pool_20261026_v2.txt. The
expansion scheduler's pool also held two other GPUs:

    npalgpu03 GPU-ac1e4bab  RTX A4000  failed the 10/6 host check (sds 0.221 > 0.096),
                                       left out of the 10/26 check as "前回不合格"
    npalgpu08 GPU-2b87b0eb  RTX A5000  unchecked on 10/26 (out of memory twice: shared)

For every run under outputs/teacher_v2/expand_500/runs/T<n>_s0_adaptive4 the GPU is
read from meta.json (host.cuda_visible_devices, recorded at run time); a run counts as
finished when its completed.json exists (in progress otherwise).

Quality of the finished sketches of the unchecked GPU against those of approved GPUs
of the same class and n, with the measures of tools/teacher_v2_check16.py: skel_px
(line amount), short (paths shorter than 5 px), off_mask (paths with half their
points farther than 8 px from the npz mask); per (class, n) means and the two-sided
Mann-Whitney U p, and the share of sketches with short >= 1 and off_mask >= 2.

Writes OUT/{runs_by_gpu.csv, excluded_gpu_runs.csv, counts.md, remake_failed_gpu.txt,
remake_failed_gpu_runs.csv, unchecked_quality.csv, unchecked_quality_per_sketch.csv,
summary.md}.

Usage: python tools/expand_gpu_audit.py
"""

import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_v2_check16 as c16  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/teacher_v2/expand_500"
OUT = REPO / "outputs/teacher_v2/expand_500_gpu_audit"
POOL = REPO / "ControlSketch/output_v2_logs/dist/gpu_pool_20261026_v2.txt"
FAILED = "GPU-ac1e4bab-0c04-767c-6641-6dc5f79cf1fd"
UNCHECKED = "GPU-2b87b0eb-64cb-e307-fc1e-e31872e28bb8"
LABEL = {FAILED: "npalgpu03 A4000 GPU-ac1e4bab（10/6 不合格）",
         UNCHECKED: "npalgpu08 A5000 GPU-2b87b0eb（10/26 未確認）"}
NS = (16, 24, 32)


def runs():
    rows = []
    for n in NS:
        for meta in sorted((ROOT / "runs" / f"T{n}_s0_adaptive4").glob("*/*/*/meta.json")):
            d = meta.parent
            m = json.loads(meta.read_text())
            rows.append({"class": d.parent.parent.name, "sample": d.parent.name, "n": n,
                         "host": m["host"]["hostname"], "gpu": m["host"]["cuda_visible_devices"],
                         "finished": (d / "completed.json").exists(), "dir": str(d)})
    return rows


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    c16.CHECKS = OUT  # paths_of_text writes its temporary SVG there
    approved = {line.split()[1] for line in POOL.read_text().splitlines() if line.strip()}
    train = Path(json.loads((ROOT / "generation.json").read_text())["train_root"])
    rows = runs()
    for r in rows:
        r["pool"] = ("approved" if r["gpu"] in approved
                     else "failed" if r["gpu"] == FAILED else "unchecked" if r["gpu"] == UNCHECKED
                     else "other")
    write_csv(OUT / "runs_by_gpu.csv", rows)
    excluded = [r for r in rows if r["pool"] != "approved"]
    write_csv(OUT / "excluded_gpu_runs.csv", excluded, list(rows[0]))

    lines = ["| GPU | n=16 | n=24 | n=32 | 画像（どれかの n） | 生成中 |", "|---|---|---|---|---|---|"]
    for gpu in (FAILED, UNCHECKED):
        mine = [r for r in rows if r["gpu"] == gpu]
        done = Counter(r["n"] for r in mine if r["finished"])
        images = {(r["class"], r["sample"]) for r in mine if r["finished"]}
        busy = [f"{r['class']}/{r['sample']} n={r['n']}" for r in mine if not r["finished"]]
        lines.append(f"| {LABEL[gpu]} | {done[16]} | {done[24]} | {done[32]} | {len(images)} | "
                     f"{'・'.join(busy) or 'なし'} |")
    other = sorted({r["gpu"] for r in rows if r["pool"] == "other"})
    counts = "\n".join(lines) + (f"\n\nその他の合格リスト外の GPU：{other}\n" if other else "\n")
    (OUT / "counts.md").write_text(counts)

    # remake candidates: images with any finished sketch from the failed GPU
    failed_runs = [r for r in rows if r["gpu"] == FAILED]
    images = sorted({(r["class"], r["sample"]) for r in failed_runs})
    (OUT / "remake_failed_gpu.txt").write_text("".join(f"{c} {s}.npz\n" for c, s in images))
    write_csv(OUT / "remake_failed_gpu_runs.csv", failed_runs, list(rows[0]))

    # quality: unchecked GPU vs approved GPUs, same class and n, finished sketches
    far_cache = {}
    per = []
    for r in rows:
        if not r["finished"] or r["pool"] not in ("approved", "unchecked"):
            continue
        key = (r["class"], r["sample"])
        if key not in far_cache:
            mask = np.load(train / r["class"] / f"{r['sample']}.npz", allow_pickle=True)["mask"] > 0
            far_cache[key] = distance_transform_edt(~mask) > c16.OFF_TOL
        svg = (Path(r["dir"]) / "final_svg.svg").read_text()
        per.append({"class": r["class"], "sample": r["sample"], "n": r["n"], "pool": r["pool"],
                    "gpu": r["gpu"], **c16.measure(svg, far_cache[key])})
    write_csv(OUT / "unchecked_quality_per_sketch.csv", per)
    groups = defaultdict(list)
    for p in per:
        groups[(p["class"], p["n"], p["pool"])].append(p)
    qrows, qlines = [], []
    for cls, n in sorted({(c, n) for c, n, pool in groups if pool == "unchecked"}):
        a, b = groups[(cls, n, "unchecked")], groups[(cls, n, "approved")]
        row = {"class": cls, "n": n, "sketches_unchecked": len(a), "sketches_approved": len(b)}
        cells = []
        for m in ("skel_px", "short", "off_mask"):
            va, vb = [x[m] for x in a], [x[m] for x in b]
            p = mannwhitneyu(va, vb).pvalue if len(set(va + vb)) > 1 else 1.0
            row.update({f"{m}_unchecked": st.mean(va), f"{m}_approved": st.mean(vb), f"{m}_p": p})
            f = 0 if m == "skel_px" else 3
            cells.append(f"{st.mean(va):.{f}f} / {st.mean(vb):.{f}f}（p {p:.2g}）")
        sa = sum(x["short"] >= 1 for x in a) / len(a)
        sb = sum(x["short"] >= 1 for x in b) / len(b)
        oa = sum(x["off_mask"] >= 2 for x in a) / len(a)
        ob = sum(x["off_mask"] >= 2 for x in b) / len(b)
        row.update(short_ge1_unchecked=sa, short_ge1_approved=sb, off_ge2_unchecked=oa, off_ge2_approved=ob)
        qrows.append(row)
        qlines.append(f"| {cls} | {n} | {len(a)} / {len(b)} | " + " | ".join(cells)
                      + f" | {sa:.1%} / {sb:.1%} | {oa:.1%} / {ob:.1%} |")
    if qrows:
        write_csv(OUT / "unchecked_quality.csv", qrows)

    # the images differ between the groups: skel_px adjusted for the mask area and
    # perimeter (least squares, skel_px ~ 1 + unchecked + area + perimeter)
    shape = {}
    for key in far_cache:
        m = (np.load(train / key[0] / f"{key[1]}.npz", allow_pickle=True)["mask"] > 0).astype(np.uint8)
        shape[key] = (float(m.mean()), int((m[1:] != m[:-1]).sum() + (m[:, 1:] != m[:, :-1]).sum()))
    alines = []
    for cls, n in sorted({(c, n) for c, n, pool in groups if pool == "unchecked"}):
        sub = groups[(cls, n, "unchecked")] + groups[(cls, n, "approved")]
        X = np.array([[1.0, p["pool"] == "unchecked", *shape[(p["class"], p["sample"])]] for p in sub])
        y = np.array([float(p["skel_px"]) for p in sub])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        dof = len(y) - X.shape[1]
        se = float(np.sqrt(((y - X @ beta) ** 2).sum() / dof * np.linalg.inv(X.T @ X)[1, 1]))
        from scipy.stats import t as student_t
        p = 2 * student_t.sf(abs(beta[1] / se), dof)
        alines.append(f"| {cls} | {n} | {beta[1]:+.1f} ± {se:.1f} | {p:.2g} |")

    text = [
        "# 合格リスト外の GPU で生成した拡張分（GPU なしの確認）",
        "",
        "合格リスト：ControlSketch/output_v2_logs/dist/gpu_pool_20261026_v2.txt。GPU は各回の meta.json"
        "（実行時の CUDA_VISIBLE_DEVICES）から。完了 = completed.json がある回。",
        "",
        "## 枚数（完了したスケッチ）",
        "",
        counts,
        f"作り直しの候補（不合格の GPU で 1 本でも生成した画像）：{len(images)} 枚 → remake_failed_gpu.txt"
        "（回ごとの一覧は remake_failed_gpu_runs.csv）",
        "",
        "## 未確認の GPU（npalgpu08 A5000 GPU-2b87b0eb）と合格 GPU の比較（同じクラス・同じ n）",
        "",
        "値は 未確認 / 合格 の平均、p は両側 Mann-Whitney U。定義は tools/teacher_v2_check16.py と同じ"
        "（skel_px：線の量、short：5 px 未満の線、off_mask：点の半分以上が前景マスクから 8 px より外の線）。",
        "",
        "| クラス | n | 本数（未確認 / 合格） | skel_px | short | off_mask | short ≥ 1 の割合 | off_mask ≥ 2 の割合 |",
        "|---|---|---|---|---|---|---|---|",
        *qlines,
        "",
        "画像は群ごとに違うので、skel_px を前景マスクの面積・周長で補正した差（最小二乗、"
        "未確認 − 合格、± 標準誤差）：",
        "",
        "| クラス | n | skel_px の差（補正後） | p |",
        "|---|---|---|---|",
        *alines,
    ]
    (OUT / "summary.md").write_text("\n".join(text) + "\n")
    tmp = OUT / ".tmp.svg"
    tmp.unlink(missing_ok=True)
    print("\n".join(text))


if __name__ == "__main__":
    main()
