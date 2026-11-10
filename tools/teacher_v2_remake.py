"""Remake, on approved GPUs only, the expansion images made on the two GPUs outside the pool.

The 162 images of outputs/teacher_v2/expand_500_gpu_audit/excluded_gpu_runs.csv (any
sketch made on npalgpu03 GPU-ac1e4bab, failed 10/6, or npalgpu08 GPU-2b87b0eb, unchecked
10/26) are generated again with the expansion's own runner and frozen code
(expand_500/code, adaptive sampling 4, seed 0, n = 16 / 24 / 32) in a new root; SAM3 is
run again (a new, empty semantic cache). Nothing of expand_500 or v2_teacher is changed.

    prepare  ROOT = outputs/teacher_v2/expand_500_remake: code -> ../expand_500/code
             (symlink; the frozen hashes are checked by the runner), manifest.json /
             selection.txt / added.txt (the 162 images, in the expansion's order), and
             generation.json = expand_500's with the plan hashes of ROOT, feature_root
             outputs/swiftsketch_data/v2_teacher_remake and training_list
             outputs/swiftsketch_data/lists/v2_remake_162.txt
    wait     (detached) every 300 s: when expand_500/READY.json exists and the expansion
             scheduler (MAIN_PID on MAIN_HOST) has exited, start expand_500/scheduler/
             scheduler.py --root ROOT --pool expand_500/scheduler/pool_20261109.txt
             --max_gpus 8 on MAIN_HOST (ROOT/scheduler/events.log); if the scheduler
             exits without READY.json, log it and start nothing
    final    after ROOT/READY.json: outputs/swiftsketch_data/v2_teacher_3000_final/<class>/
             <file>, symlinks to v2_teacher_remake (the 162) or v2_teacher (the other
             2,838), lists/v2_3000_final.txt (= expand_500/selection.txt) and the checks
             (CHECK/summary.md, per_image.csv; the root's manifest.json):
               every n = 16 / 24 / 32 run made on a GPU of gpu_pool_20261026_v2.txt
               svg_<n>s = the run's final_svg.svg; image / mask / attn_map / caption =
               the original npz; CLIPMiddle_layer4_features present and finite
    sam3diff after ROOT/READY.json: per image, the original (expand_500) and the new
             SAM3 masks of each element (IoU), the elements kept, and the initial
             strokes per element (meta.json effective_parts) -> CHECK/sam3_diff*.

Usage: python tools/teacher_v2_remake.py prepare | wait | final | sam3diff
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TV2 = REPO / "outputs/teacher_v2"
EXPAND = TV2 / "expand_500"
ROOT = TV2 / "expand_500_remake"
AUDIT = TV2 / "expand_500_gpu_audit/excluded_gpu_runs.csv"
DATA = REPO / "outputs/swiftsketch_data"
FEATURES_REMAKE = DATA / "v2_teacher_remake"
FINAL = DATA / "v2_teacher_3000_final"
FINAL_LIST = DATA / "lists/v2_3000_final.txt"
CHECK = TV2 / "final_3000_check"
POOL = REPO / "ControlSketch/output_v2_logs/dist/gpu_pool_20261026_v2.txt"
SCHED_POOL = EXPAND / "scheduler/pool_20261109.txt"
MAIN_HOST, MAIN_PID = "npalgpu03", 3145522
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
NS = (16, 24, 32)
KEYS = ("image", "mask", "attn_map", "caption")


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, text):
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} exists with other content")
        return
    path.write_text(text)


def remake_images():
    rows = list(csv.DictReader(AUDIT.open()))
    wanted = {(r["class"], r["sample"] + ".npz") for r in rows}
    plan = json.loads((EXPAND / "manifest.json").read_text())
    ordered = [tuple(x) for x in plan["added"] if tuple(x) in wanted]
    assert len(ordered) == len(wanted), (len(ordered), len(wanted))
    return ordered


def prepare():
    ROOT.mkdir(exist_ok=True)
    code = ROOT / "code"
    if not code.exists():
        code.symlink_to(Path("../expand_500/code"))
    images = remake_images()
    base = json.loads((EXPAND / "manifest.json").read_text())
    manifest = {"seed": base["seed"], "train_root": base["train_root"], "stroke_counts": base["stroke_counts"],
                "remake_of": str(EXPAND), "reason": "made on GPUs outside gpu_pool_20261026_v2.txt",
                "source_list": str(AUDIT), "added": [list(x) for x in images],
                "selection": [list(x) for x in images]}
    lines = "".join(f"{c} {n}\n" for c, n in images)
    write_new(ROOT / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    write_new(ROOT / "selection.txt", lines)
    write_new(ROOT / "added.txt", lines)
    generation = json.loads((EXPAND / "generation.json").read_text())
    if not (ROOT / "generation.json").exists():
        generation.update({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "remake_of": str(EXPAND / "generation.json"),
            "plan_sha256": {n: digest(ROOT / n) for n in ("manifest.json", "selection.txt", "added.txt")},
            "policy": "remake on approved GPUs the expansion images made on GPU-ac1e4bab / GPU-2b87b0eb; "
                      "same frozen code, adaptive4, seed 0; new SAM3 cache",
            "feature_root": str(FEATURES_REMAKE),
            "training_list": str(DATA / "lists/v2_remake_162.txt"),
        })
        (ROOT / "generation.json").write_text(json.dumps(generation, indent=2) + "\n")
    print(f"{len(images)} images -> {ROOT}: {Counter(c for c, _ in images)}")


def ssh(host, cmd):
    return subprocess.run(["timeout", "60", "ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                          capture_output=True, text=True)


def wait():
    log(f"WAIT for {EXPAND}/READY.json and the exit of pid {MAIN_PID} on {MAIN_HOST}")
    while True:
        alive = ssh(MAIN_HOST, f"kill -0 {MAIN_PID}")
        if alive.returncode == 255:  # ssh failed: unknown
            log("ssh failed; retry")
        elif alive.returncode != 0:
            if not (EXPAND / "READY.json").exists():
                log("MAIN_ENDED_WITHOUT_READY: the expansion scheduler exited, READY.json missing; nothing started")
                return 1
            (ROOT / "scheduler").mkdir(exist_ok=True)
            events = ROOT / "scheduler/events.log"
            cmd = (f"cd {ROOT} && (setsid nohup {PY} -u {EXPAND}/scheduler/scheduler.py --root {ROOT} "
                   f"--pool {SCHED_POOL} --max_gpus 8 --interval 60 >> {events} 2>&1 < /dev/null &); sleep 5; "
                   f"ps -u $USER -o pid=,args= | grep 'scheduler.py --root {ROOT}' | grep -v grep")
            out = ssh(MAIN_HOST, cmd)
            log(f"STARTED remake scheduler on {MAIN_HOST}: {out.stdout.strip()} {out.stderr.strip()}")
            (ROOT / "scheduler/scheduler.pid").write_text(out.stdout.strip() + "\n")
            return 0
        time.sleep(300)


def final():
    import numpy as np

    if not (ROOT / "READY.json").exists():
        raise SystemExit("remake not finished (no READY.json)")
    approved = {line.split()[1] for line in POOL.read_text().splitlines() if line.strip()}
    train = Path(json.loads((EXPAND / "manifest.json").read_text())["train_root"])
    remade = {tuple(x) for x in json.loads((ROOT / "manifest.json").read_text())["added"]}
    selection = [tuple(line.split()) for line in (EXPAND / "selection.txt").read_text().splitlines() if line.strip()]
    v2_1200 = {tuple(line.split()) for line in (TV2 / "selection_v2.txt").read_text().splitlines() if line.strip()}
    CHECK.mkdir(exist_ok=True)
    rows, entries = [], {}
    for cls, name in selection:
        stem = Path(name).stem
        source = (FEATURES_REMAKE if (cls, name) in remade else DATA / "v2_teacher") / cls / name
        if (cls, name) in remade:
            dirs = {n: ROOT / "runs" / f"T{n}_s0_adaptive4" / cls / stem / f"{stem}_{n}_strokes_T{n}_s0_adaptive4"
                    for n in NS}
        elif (cls, name) in v2_1200:
            dirs = {n: TV2 / "runs" / f"T{n}_s0" / cls / stem / f"{stem}_{n}_strokes_T{n}_s0" for n in NS}
        else:
            dirs = {n: EXPAND / "runs" / f"T{n}_s0_adaptive4" / cls / stem / f"{stem}_{n}_strokes_T{n}_s0_adaptive4"
                    for n in NS}
        problems, gpus = [], {}
        with np.load(source, allow_pickle=True) as d, np.load(train / cls / name, allow_pickle=True) as o:
            for k in KEYS:
                if not (d[k].shape == o[k].shape and np.array_equal(d[k], o[k])):
                    problems.append(f"{k} differs")
            f = d["CLIPMiddle_layer4_features"] if "CLIPMiddle_layer4_features" in d.files else np.zeros(0)
            if f.size == 0 or not np.isfinite(f).all():
                problems.append("features")
            for n in NS:
                meta = json.loads((dirs[n] / "meta.json").read_text())
                gpus[n] = meta["host"]["cuda_visible_devices"]
                if gpus[n] not in approved:
                    problems.append(f"n{n} gpu {gpus[n]}")
                if str(d[f"svg_{n}s"]) != (dirs[n] / "final_svg.svg").read_text():
                    problems.append(f"svg_{n}s differs from {dirs[n]}")
        group = "remade" if (cls, name) in remade else "v2_1200" if (cls, name) in v2_1200 else "expansion"
        rows.append({"class": cls, "file": name, "group": group, "source": str(source),
                     **{f"gpu_n{n}": gpus.get(n, "") for n in NS}, "problems": "; ".join(problems)})
        entries[f"{cls}/{name}"] = {"source": str(source), "sha256": digest(source), "group": group}
    with (CHECK / "per_image.csv").open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["problems"]]
    if not bad:
        for cls, name in selection:
            link = FINAL / cls / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(entries[f"{cls}/{name}"]["source"])
            elif str(link.readlink()) != entries[f"{cls}/{name}"]["source"]:
                raise SystemExit(f"{link} points elsewhere")
        write_new(FINAL / "manifest.json", json.dumps({"list": str(FINAL_LIST), "files": entries}, indent=2) + "\n")
        write_new(FINAL_LIST, (EXPAND / "selection.txt").read_text())
    groups = Counter(r["group"] for r in rows)
    text = ["# 学習データ 3,000 枚（作り直しを参照）の確認", "",
            f"- 画像：{len(rows)}（{dict(groups)}）",
            f"- 問題のあった画像：{len(bad)}" + ("（per_image.csv の problems）" if bad else ""),
            "- 確認：3 つの n すべてが合格リストの GPU、svg_<n>s = 各回の final_svg.svg、"
            "image・mask・attn_map・caption = 元の npz、特徴量あり（有限）",
            f"- データ：{FINAL}（シンボリックリンク）" if not bad else "- データ・一覧は作っていない",
            f"- 一覧：{FINAL_LIST}" if not bad else ""]
    (CHECK / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 1 if bad else 0


def sam3diff():
    import numpy as np

    if not (ROOT / "READY.json").exists():
        raise SystemExit("remake not finished (no READY.json)")
    CHECK.mkdir(exist_ok=True)
    rows, elem_rows = [], []
    for cls, name in [tuple(x) for x in json.loads((ROOT / "manifest.json").read_text())["added"]]:
        stem = Path(name).stem
        for n in NS:
            tag = f"T{n}_s0_adaptive4"
            old_dir = EXPAND / "runs" / tag / cls / stem / f"{stem}_{n}_strokes_{tag}"
            new_dir = ROOT / "runs" / tag / cls / stem / f"{stem}_{n}_strokes_{tag}"
            old_meta, new_meta = (json.loads((d / "meta.json").read_text()) for d in (old_dir, new_dir))
            old_alloc = {p["name"]: p["n_strokes"] for p in old_meta["effective_parts"]}
            new_alloc = {p["name"]: p["n_strokes"] for p in new_meta["effective_parts"]}
            row = {"class": cls, "sample": stem, "n": n,
                   "elements_old": len([k for k in old_alloc if k != "outline"]),
                   "elements_new": len([k for k in new_alloc if k != "outline"]),
                   "lost": "|".join(sorted(set(old_alloc) - set(new_alloc))),
                   "gained": "|".join(sorted(set(new_alloc) - set(old_alloc))),
                   "allocation_changed": old_alloc != new_alloc}
            if n == 16:  # masks: one segmentation per image (shared by the three n)
                masks = []
                for base, meta in ((EXPAND, old_meta), (ROOT, new_meta)):
                    path = base / "runs/_semantic_cache" / meta["cache_hash"] / f"masks_{meta['segmentation_key']}.npz"
                    m = np.load(path)
                    masks.append({str(k): m[f"mask_{i:04d}"] > 0.5 for i, k in enumerate(m["names"])})
                for k in sorted(set(masks[0]) | set(masks[1])):
                    a, b = masks[0].get(k), masks[1].get(k)
                    iou = (float((a & b).sum() / max((a | b).sum(), 1)) if a is not None and b is not None
                           and a.shape == b.shape else float("nan"))
                    elem_rows.append({"class": cls, "sample": stem, "element": k, "in_old": a is not None,
                                      "in_new": b is not None, "iou": iou})
            rows.append(row)
    for path, data in ((CHECK / "sam3_diff_runs.csv", rows), (CHECK / "sam3_diff_masks.csv", elem_rows)):
        with path.open("w", newline="") as s:
            w = csv.DictWriter(s, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    ious = [r["iou"] for r in elem_rows if r["iou"] == r["iou"]]
    both = len(ious)
    only_old = sum(r["in_old"] and not r["in_new"] for r in elem_rows)
    only_new = sum(r["in_new"] and not r["in_old"] for r in elem_rows)
    text = ["# SAM 3：元のキャッシュと作り直しの差（162 枚）", "",
            f"- 要素のマスク（両方にある {both} 個）の IoU：平均 {np.mean(ious):.3f}・中央値 {np.median(ious):.3f}・"
            f"最小 {np.min(ious):.3f}；0.9 未満 {sum(i < 0.9 for i in ious)} 個、0.5 未満 {sum(i < 0.5 for i in ious)} 個",
            f"- 元だけにある要素：{only_old} 個、作り直しだけにある要素：{only_new} 個",
            "- 取れた要素の数（outline を除く、n = 16 の meta.json）が違う画像："
            f"{sum(r['elements_old'] != r['elements_new'] for r in rows if r['n'] == 16)} 枚"]
    for n in NS:
        text.append(f"- 初期配置の本数の配分（要素ごとの本数）が変わった画像、n = {n}："
                    f"{sum(r['allocation_changed'] for r in rows if r['n'] == n)} 枚")
    (CHECK / "sam3_diff.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"prepare": prepare, "wait": wait, "final": final, "sam3diff": sam3diff}
    if cmd not in actions:
        raise SystemExit(__doc__)
    return actions[cmd]()


if __name__ == "__main__":
    sys.exit(main())
