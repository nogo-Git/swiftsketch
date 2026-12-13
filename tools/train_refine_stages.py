"""Are the elements lost on the training images too? The refinement stages of tools/swiftsketch_refine_stages.py
on 120 training images and on the 120 hold-out images of the comparison with the optimization, on the CPU
(the user's request of 12/13, the seminar's comment of 12/11: find with the training images where the elements
are lost).

Images
    train     120 of the 3,000 training images (outputs/swiftsketch_data/lists/v2_3000_final.txt): per class
              10 of the first 1,200 (the rows of outputs/points_weight/contours_v2_3000_final.csv whose run is
              under outputs/teacher_v2/runs) and 10 of the added 1,800 (expand_500 and expand_500_remake), drawn
              with random.Random(SELECT_SEED).sample from the sorted names -> OUT/lists/train120.txt,
              OUT/selection.json
    heldout   outputs/swiftsketch_eval/final/lists/opt120.txt (as refine_stages)

Students (seed 0, n as asked; one diffusion sample per image as ncond.generate_n: guidance 2.5, 50 steps, the
generator seeded with seed * 1000 + n, the images in list order in batches of 24)
    raw_iii500   the diffusion of (iii) 500 (outputs/swiftsketch_runs_3000/cond_iii), no refinement
    iii500       raw_iii500 through the refinement of (iii) 500
    F1           raw_iii500 through the refinement of F1 (its diffusion is the same file as (iii) 500's)
    raw_ii500    the diffusion of (ii) 500 (outputs/swiftsketch_runs_3000/cond_ii), no refinement
    ii500        raw_ii500 through the refinement of (ii) 500
    F1cs         raw_ii500 through the refinement of F1cs (its diffusion is the same file as (ii) 500's)
Teachers (the n-stroke SVG, 512 canvas, stroke-width 5.0)
    teacher_V2   train: svg_<n>s of v2_teacher_3000_final (what (iii) 500 and F1 were trained on);
                 heldout: the V2 runs of outputs/opt_compare (as the final evaluation)
    teacher_CS   train: svg_<n>s of cs_teacher; heldout: outputs/opt_compare/inputs (as the final evaluation)

Scores (w5: stroke-width 5.0 at 512): F4 (tools/measure_edge_prf.py, sigma 4, the TEED of the reference image),
Recognition (the CLIP scorer on the CPU, tools/swiftsketch_recognition_full.py), R_out / R_elem
(tools/swiftsketch_final_summary.part_recall). The element references are built for both sets in the same
way from the run of the optimization of each image: meta.json (effective_parts without the outline,
cache_hash, segmentation_key) and the masks of runs/_semantic_cache, mapped to the original frame with the
reframing computed from the npz mask (as swiftsketch_final_summary.HeldoutReference). The training images'
reference images and TEED are made on the CPU (tools/swiftsketch_eval.py refs's steps) under OUT/refs/train;
the hold-out ones are outputs/swiftsketch_eval/refs/heldout.

    select                 the 120 training images
    check                  OUT/check.md: the reframing against config.npy, the element lists against the SAM 3
                           JSONs, image / mask / features of the two teachers' npz, and R_out / R_elem of the
                           existing refine_stages sketches with these references against its per_image.csv;
                           TEED on the CPU of the 120 hold-out references against the existing ones
    refs                   reference images and TEED (CPU) of the training images
    gen N                  the students (mysketch_env)
    teachers N             the teachers' w5 images
    score N                (mysketch_env_qwen) -> OUT/per_image_n<N>.csv
    report N               OUT/report_n<N>.md, table_n<N>.csv, tests_n<N>.csv

OUT = outputs/swiftsketch_eval/train_refine_stages (TRS_OUT to change it, TRS_LIMIT=k: the first k images of
each list, for a trial). Run under nice 10 with OMP_NUM_THREADS=4 and CUDA_VISIBLE_DEVICES= (CPU).
"""

import csv
import glob
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SS = REPO / "SwiftSketch"
D = REPO / "outputs/swiftsketch_data"
EV = REPO / "outputs/swiftsketch_eval"
OPT = REPO / "outputs/opt_compare"
OUT = Path(os.environ.get("TRS_OUT", EV / "train_refine_stages"))
LIMIT = int(os.environ.get("TRS_LIMIT", "0"))
TRAIN_LIST = D / "lists/v2_3000_final.txt"
CONTOURS_CSV = REPO / "outputs/points_weight/contours_v2_3000_final.csv"
HELDOUT_LIST = EV / "final/lists/opt120.txt"
OLD_STAGES = EV / "refine_stages"
HELDOUT_REFS = EV / "refs/heldout"
PY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
EVAL = Path.home() / "sketch/eval"
TEED_REPO = Path.home() / "sketch/TEED"
SELECT_SEED = 20261213
PER_GROUP = 10
CLASSES = ("bird", "cat", "dog", "elephant", "fish", "lion")
SEED = 0
BATCH = 24
R3 = REPO / "outputs/swiftsketch_runs_3000"
DIFFUSIONS = {"iii500": R3 / "cond_iii/final.json", "ii500": R3 / "cond_ii/final.json"}
EXTRA_REFINE = {"iii500": ("F1", REPO / "outputs/auto_improve/runs/it06_P_E3_10k/model000010000.pt"),
                "ii500": ("F1cs", REPO / "outputs/cs_f1/runs/F1cs/model000010000.pt")}
EXTRA_SPEC = {"F1": REPO / "outputs/auto_improve/final_eval/runs/F1/final.json"}
STUDENTS = ("raw_iii500", "iii500", "F1", "raw_ii500", "ii500", "F1cs")
TEACHERS = ("teacher_V2", "teacher_CS")
METHODS = TEACHERS + STUDENTS
TEACHER_OF = {"raw_iii500": "teacher_V2", "iii500": "teacher_V2", "F1": "teacher_V2",
              "raw_ii500": "teacher_CS", "ii500": "teacher_CS", "F1cs": "teacher_CS"}
SETS = ("train", "heldout")
METRICS = ("F4", "R_out", "R_elem", "Recognition")
NAMES = {"teacher_V2": "教師 V2", "teacher_CS": "教師 ControlSketch", "raw_iii500": "(iii) 500 精製の前",
         "iii500": "(iii) 500 精製の後", "F1": "F1 精製の後", "raw_ii500": "(ii) 500 精製の前",
         "ii500": "(ii) 500 精製の後", "F1cs": "F1cs 精製の後", "train": "学習画像 120", "heldout": "取り分け 120"}


def rows_of(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line.strip()]


def items(image_set):
    path = OUT / "lists/train120.txt" if image_set == "train" else HELDOUT_LIST
    rows = rows_of(path)
    return rows[:LIMIT] if LIMIT else rows


def data_root(image_set, teacher="V2"):
    if image_set == "heldout":
        return D / "heldout"
    return D / ("v2_teacher_3000_final" if teacher == "V2" else "cs_teacher")


def refs_dir(image_set):
    return OUT / "refs/train" if image_set == "train" else HELDOUT_REFS


def train_runs():
    """{stem: run dir} of the 3,000 training images (the runs that made their teacher and SAM 3 masks)"""
    return {Path(r["file"]).stem: REPO / r["run"] for r in csv.DictReader(CONTOURS_CSV.open(newline=""))}


def first_group(run):
    return Path(run).relative_to(REPO).parts[:3] == ("outputs", "teacher_v2", "runs")


def choose(rows, runs, seed=SELECT_SEED, per_group=PER_GROUP):
    """{class: {"first": [names], "added": [names]}}: per class per_group of each group, sorted names, one rng"""
    rng = random.Random(seed)
    out = {}
    for cls in sorted({c for c, _ in rows}):
        names = sorted(f for c, f in rows if c == cls)
        first = [f for f in names if first_group(runs[Path(f).stem])]
        added = [f for f in names if not first_group(runs[Path(f).stem])]
        out[cls] = {"first": sorted(rng.sample(first, per_group)), "added": sorted(rng.sample(added, per_group)),
                    "first_total": len(first), "added_total": len(added)}
    return out


def select():
    rows = rows_of(TRAIN_LIST)
    runs = train_runs()
    if sorted(Path(f).stem for _, f in rows) != sorted(runs):
        raise SystemExit("the list and the contour CSV do not name the same 3,000 images")
    picks = choose(rows, runs)
    path = OUT / "lists/train120.txt"
    lines = [f"{c} {f}" for c in sorted(picks) for g in ("first", "added") for f in picks[c][g]]
    if path.exists() and path.read_text().split("\n")[:-1] != lines:
        raise SystemExit(f"{path} is there with another selection")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    first_1200 = {f for _, f in rows_of(D / "lists/v2_1200_v2.txt")}
    record = {"seed": SELECT_SEED, "how": "random.Random(seed).sample(sorted names, 10): per class (bird, cat, dog, "
              "elephant, fish, lion in this order) first the first group, then the added group",
              "first_group": "contours_v2_3000_final.csv run under outputs/teacher_v2/runs",
              "first_group_equals_v2_1200_v2_txt": {f for _, f in rows if first_group(runs[Path(f).stem])} == first_1200,
              "picks": picks}
    (OUT / "selection.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(lines)} images -> {path}")
    return 0


# ---------------------------------------------------------------- element references

def run_dir(image_set, cls, stem, _runs={}):
    if image_set == "train":
        if not _runs:
            _runs.update(train_runs())
        return _runs[stem]
    found = glob.glob(str(OPT / f"runs/T16_s0/{cls}/{stem}/*/meta.json"))
    if len(found) != 1:
        raise SystemExit(f"heldout {cls}/{stem}: {len(found)} V2 runs")
    return Path(found[0]).parent


def npz_mask(image_set, cls, stem):
    with np.load(data_root(image_set) / cls / f"{stem}.npz", allow_pickle=True) as d:
        return np.asarray(d["mask"], dtype=np.float32)


def element_names(meta):
    return [p["name"] for p in meta["effective_parts"] if p["name"] != "outline"]


class Reference:
    """outline and element contours of an image of a set, from its optimization run (cached); as
    swiftsketch_final_summary.HeldoutReference but the elements and masks from the run's meta.json"""

    def __init__(self, image_set):
        self.image_set = image_set
        self.cache = {}

    def __call__(self, cls, sample):
        if sample in self.cache:
            return self.cache[sample]
        from scipy.ndimage import binary_erosion, distance_transform_edt

        import swiftsketch_final_summary as summary
        from make_review_c2c3_figure import to_original

        mask = npz_mask(self.image_set, cls, sample)
        fg = mask > 0
        outline = fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))
        near_outline = distance_transform_edt(~outline) <= summary.SIGMA
        run = run_dir(self.image_set, cls, sample)
        meta = json.loads((run / "meta.json").read_text())
        cache = run.parents[3] / "_semantic_cache" / meta["cache_hash"]
        masks = np.load(cache / f"masks_{meta['segmentation_key']}.npz")
        names = list(masks["names"])
        config = summary.reframe(mask)
        contours = {}
        for name in element_names(meta):
            if name not in names:
                continue
            m = to_original(masks[f"mask_{names.index(name):04d}"], config)
            edge = m & ~binary_erosion(m, np.ones((3, 3), dtype=bool))
            contour = edge & ~near_outline
            if contour.sum() >= summary.MIN_PX:
                contours[name] = contour
        self.cache[sample] = (outline, contours)
        return self.cache[sample]


def recall(reference, cls, sample, png):
    import swiftsketch_final_summary as summary

    item = {"class": cls, "sample": sample, "sketch": str(png)}
    summary.part_recall(item, reference)
    return item["R_out"], item["R_elem"]


def check():
    """OUT/check.md"""
    import swiftsketch_final_summary as summary

    lines = ["# 学習画像の精製の段階：始める前の確かめ", ""]
    # 1. the reframing and the element lists
    for image_set in SETS:
        bad, n_ok, listed_bad, listed_n = [], 0, [], 0
        for cls, f in items(image_set):
            stem = Path(f).stem
            run = run_dir(image_set, cls, stem)
            config = np.load(run / "config.npy", allow_pickle=True).item()
            mine = summary.reframe(npz_mask(image_set, cls, stem))
            for k in ("original_center_x", "original_center_y", "scale_w", "scale_h"):
                theirs = config.get(k)
                if (theirs is None) != (k not in mine) or (theirs is not None and abs(theirs - mine[k]) > 1e-9):
                    bad.append(f"{stem} {k}: config {theirs}, mask {mine.get(k)}")
            n_ok += 1
            sam3 = (OPT / "sam3" if image_set == "heldout" else REPO / "outputs/teacher_v2/sam3") / cls / f"{stem}.json"
            if sam3.exists():
                listed_n += 1
                listed = list(json.loads(sam3.read_text())["n_strokes_n16"])
                names = element_names(json.loads((run / "meta.json").read_text()))
                if listed != names:
                    listed_bad.append(f"{stem}: run {names}, sam3 {listed}")
        lines += [f"## {NAMES[image_set]}", "",
                  f"- 縮尺と中心（npz のマスクから計算した値と、最適化の実行の config.npy）：{n_ok} 枚、食い違い {len(bad)}",
                  *[f"  - {b}" for b in bad[:20]],
                  f"- 構成要素の一覧（meta.json の effective_parts と SAM 3 の JSON の n_strokes_n16）：JSON のある "
                  f"{listed_n} 枚、食い違い {len(listed_bad)}", *[f"  - {b}" for b in listed_bad[:20]], ""]
    # 2. the two teachers' npz of the training images
    diff = []
    for cls, f in items("train"):
        with np.load(data_root("train", "V2") / cls / f, allow_pickle=True) as a, \
                np.load(data_root("train", "CS") / cls / f, allow_pickle=True) as b:
            for k in ("image", "mask", "CLIPMiddle_layer4_features"):
                if not np.array_equal(np.asarray(a[k]), np.asarray(b[k])):
                    diff.append(f"{f} {k}")
    lines += ["## 学習画像の 2 つの教師の npz", "",
              f"- image・mask・CLIP の特徴（拡散の条件）が V2 の教師と ControlSketch の教師で同じか：食い違い {len(diff)}",
              *[f"  - {d}" for d in diff[:20]], ""]
    # 3. R_out / R_elem of the existing refine_stages sketches with the new references
    reference = Reference("heldout")
    old = list(csv.DictReader((OLD_STAGES / "per_image.csv").open(newline="")))
    keep = {Path(f).stem for _, f in items("heldout")}
    worst = {"R_out": 0.0, "R_elem": 0.0}
    count = 0
    for r in old:
        if r["sample"] not in keep:
            continue
        png = OLD_STAGES / "gen" / r["cond"] / r["variant"] / r["class"] / r["sample"] / f"n{r['n']}_s0_w5.png"
        ro, re_ = recall(reference, r["class"], r["sample"], png)
        for m, v in (("R_out", ro), ("R_elem", re_)):
            old_v = float(r[m])
            d = 0.0 if (v != v and old_v != old_v) else abs(v - old_v)
            worst[m] = max(worst[m], d)
        count += 1
    lines += ["## 作った参照で refine_stages の値を再現できるか（取り分けの 120 枚）", "",
              f"- `{OLD_STAGES.relative_to(REPO)}/per_image.csv` の {count} 行（(iii)・(ii) × 精製なし・公開の精製・"
              f"学習し直した精製 × n 16・24・32）の画像を、新しい参照で採点し直した",
              f"- 差の絶対値の最大：R_out {worst['R_out']:.2e}、R_elem {worst['R_elem']:.2e}", ""]
    # 4. TEED on the CPU against the existing hold-out TEED
    tdir = OUT / "check/teed_heldout_cpu"
    teed(items("heldout"), HELDOUT_REFS, tdir, HELDOUT_REFS)
    from PIL import Image
    diffs = []
    for cls, f in items("heldout"):
        stem = Path(f).stem
        a = np.asarray(Image.open(HELDOUT_REFS / "teed" / cls / f"{stem}_teed.png").convert("L"), dtype=np.float64)
        b = np.asarray(Image.open(tdir / "teed" / cls / f"{stem}_teed.png").convert("L"), dtype=np.float64)
        diffs.append((np.abs(a - b).max(), float(((a < 128) != (b < 128)).mean())))
    lines += ["## TEED を CPU で作り直したときの違い（取り分けの 120 枚の参照画像）", "",
              f"- 画素値の差の最大 {max(d for d, _ in diffs):.0f}（0〜255）、128 で 2 値にしたときに食い違う画素の割合の"
              f"最大 {max(s for _, s in diffs):.2e}、平均 {st.mean(s for _, s in diffs):.2e}", ""]
    (OUT / "check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------- reference images and TEED

def teed(rows, image_dir, out, source_refs=None):
    """TEED on the CPU of the reference images of rows (image_dir/<cls>/<stem>.png) -> out/teed"""
    trows = [{"reference_image": str((image_dir / c / f"{Path(f).stem}.png").resolve()), "class_name": c,
              "sample_id": Path(f).stem[len(c) + 1:]} for c, f in rows]
    if all((out / "teed" / r["class_name"] / f"{r['class_name']}_{r['sample_id']}_teed.png").exists() for r in trows):
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / "teed_input.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]))
        w.writeheader()
        w.writerows(trows)
    subprocess.run([QPY, str(EVAL / "generate_teed_inputs.py"), "--input-csv", str(out / "teed_input.csv"),
                    "--output-dir", str(out / "teed"), "--output-csv", str(out / "teed.csv"),
                    "--teed-repo", str(TEED_REPO), "--device", "cpu"], check=True, cwd=EVAL,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def refs():
    """as tools/swiftsketch_eval.py refs, the TEED on the CPU"""
    sys.path.insert(0, str(SS))
    import utils.sketch_utils as sketch_utils

    out = refs_dir("train")
    for cls, f in items("train"):
        path = out / cls / f"{Path(f).stem}.png"
        if not path.exists():
            entry = sketch_utils.load_entry(str(data_root("train") / cls / f))
            path.parent.mkdir(parents=True, exist_ok=True)
            sketch_utils.create_masked_image(entry["image"], entry["mask"]).save(path)
    teed(items("train"), out, out)
    print(f"refs: {len(items('train'))} -> {out}")
    return 0


# ---------------------------------------------------------------- generation

def gen_dir(image_set, method):
    return OUT / "gen" / image_set / method


def gen(n):
    import torch

    sys.path.insert(0, str(SS))
    os.chdir(SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:  # a training loss only; sampling never calls it
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as sketch_utils
    from ncond.generate_n import FEATURES_KEY, Sampler, load, write_sketch
    from utils.fixseed import fixseed
    from swiftsketch_final_eval import redraw

    f1 = json.loads(EXTRA_SPEC["F1"].read_text())
    if Path(f1["diffusion"]) != Path(json.loads(DIFFUSIONS["iii500"].read_text())["diffusion"]) or \
            Path(f1["refine"]) != EXTRA_REFINE["iii500"][1]:
        raise SystemExit("F1's final.json is not (iii) 500's diffusion with the F1 refinement")
    for diff, spec_path in DIFFUSIONS.items():
        spec = json.loads(spec_path.read_text())
        assert spec["cut_from"] == 0
        sampler = Sampler(spec["diffusion"], spec["refine"], 2.5)
        extra_name, extra_path = EXTRA_REFINE[diff]
        refiners = {diff: sampler.refine, extra_name: load(str(extra_path))[1]}
        methods = (f"raw_{diff}", *refiners)
        for image_set in SETS:
            rows = items(image_set)
            targets = {m: [gen_dir(image_set, m) / c / Path(f).stem / f"n{n}_s{SEED}.svg" for c, f in rows]
                       for m in methods}
            if all(t.with_name(f"n{n}_s{SEED}_w5.png").exists() for ts in targets.values() for t in ts):
                continue
            features = [sketch_utils.load_entry(str(data_root(image_set) / c / f))[FEATURES_KEY] for c, f in rows]
            fixseed(SEED * 1000 + n)
            for k in range(0, len(rows), BATCH):
                feats = torch.stack(features[k:k + BATCH])
                with torch.no_grad():
                    raw = sampler(feats, n, refine=False)
                    t0 = torch.zeros(feats.shape[0], dtype=torch.long)
                    points = {f"raw_{diff}": raw,
                              **{m: r(x=raw, timesteps=t0, image_features=feats) for m, r in refiners.items()}}
                for m in methods:
                    for p, t in zip(points[m].cpu(), targets[m][k:k + BATCH]):
                        write_sketch(p, sampler.args, t)
                print(f"{diff} {image_set} n={n}: batch {k // BATCH + 1} of {-(-len(rows) // BATCH)}", flush=True)
            for m in methods:
                redraw(gen_dir(image_set, m), rows, f"n{n}_s{SEED}")
            print(f"{diff} {image_set} n={n}: {len(rows)} x {len(methods)}", flush=True)
    return 0


def teacher_svg(image_set, method, cls, f, n):
    stem = Path(f).stem
    if image_set == "heldout" and method == "teacher_V2":
        return (OPT / f"runs/T{n}_s0/{cls}/{stem}/{stem}_{n}_strokes_T{n}_s0/final_svg.svg").read_text()
    root = (OPT / "inputs") if image_set == "heldout" else data_root("train", method.split("_")[1])
    with np.load(root / cls / f, allow_pickle=True) as d:
        return str(d[f"svg_{n}s"])


def teachers(n):
    import cairosvg

    for image_set in SETS:
        for method in TEACHERS:
            for cls, f in items(image_set):
                png = gen_dir(image_set, method) / cls / Path(f).stem / f"n{n}_s0_w5.png"
                if png.exists():
                    continue
                text = teacher_svg(image_set, method, cls, f, n)
                if 'width="512"' not in text or not re.search(r'stroke-width="5\.0"', text):
                    raise SystemExit(f"{method} {cls}/{f} n={n}: not a 512 canvas with stroke-width 5.0")
                png.parent.mkdir(parents=True, exist_ok=True)
                (png.parent / f"n{n}_s0.svg").write_text(text)
                tmp = png.with_suffix(".tmp")
                tmp.write_bytes(cairosvg.svg2png(bytestring=text.encode(), output_width=512, output_height=512,
                                                 background_color="white"))
                tmp.replace(png)
            print(f"{method} {image_set} n={n}: {len(items(image_set))}", flush=True)
    return 0


# ---------------------------------------------------------------- scores

def score(n):
    import swiftsketch_recognition_full as rf

    scorer = rf.scorer()
    tag = f"n{n}_s{SEED}_w5"
    out_rows = []
    for image_set in SETS:
        rows = items(image_set)
        reference = Reference(image_set)
        for method in METHODS:
            gdir = gen_dir(image_set, method)
            sdir = gdir / "scores"
            sdir.mkdir(parents=True, exist_ok=True)
            with (sdir / f"{tag}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
                for c, name in rows:
                    s = Path(name).stem
                    w.writerow([refs_dir(image_set) / c / f"{s}.png", gdir / c / s / f"{tag}.png", c, n, s])
            prf = sdir / f"{tag}_edge_prf.csv"
            if not prf.exists():
                subprocess.run([PY, str(REPO / "tools/measure_edge_prf.py"), "--inputs", str(sdir), "--conditions", tag,
                                "--teed", str(refs_dir(image_set) / "teed"), "--output", str(prf)], check=True, cwd=REPO)
            f4 = {r["sample_id"]: float(r["f_score"]) for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0}
            for c, name in rows:
                s = Path(name).stem
                png = gdir / c / s / f"{tag}.png"
                prob = rf.probabilities(scorer, str(png))
                r_out, r_elem = recall(reference, c, s, png)
                out_rows.append({"set": image_set, "method": method, "n": n, "class": c, "sample": s, "F4": f4[s],
                                 "R_out": r_out, "R_elem": r_elem,
                                 "Recognition": float(prob[rf.class_index(scorer, c)])})
            print(f"{image_set} {method} n={n}: " + " ".join(
                f"{m} {np.nanmean([r[m] for r in out_rows[-len(rows):]]):.3f}" for m in METRICS), flush=True)
    path = OUT / f"per_image_n{n}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"-> {path}")
    return 0


# ---------------------------------------------------------------- report

def retention(student, teacher):
    """mean(student) / mean(teacher) over the images where both are defined"""
    ok = ~(np.isnan(student) | np.isnan(teacher))
    return float(student[ok].mean() / teacher[ok].mean())


def bootstrap_ratio_diff(sa, ta, sb, tb, reps=10000, seed=0):
    """95 % interval of retention(a) - retention(b), resampling the images of each set"""
    rng = np.random.default_rng(seed)
    oka, okb = ~(np.isnan(sa) | np.isnan(ta)), ~(np.isnan(sb) | np.isnan(tb))
    sa, ta, sb, tb = sa[oka], ta[oka], sb[okb], tb[okb]
    ia = rng.integers(0, len(sa), (reps, len(sa)))
    ib = rng.integers(0, len(sb), (reps, len(sb)))
    d = sa[ia].mean(1) / ta[ia].mean(1) - sb[ib].mean(1) / tb[ib].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def report(n):
    from scipy.stats import mannwhitneyu, wilcoxon

    vals = {}
    for r in csv.DictReader((OUT / f"per_image_n{n}.csv").open(newline="")):
        for m in METRICS:
            vals[(r["set"], r["method"], m, r["sample"])] = float(r[m])
    samples = {s: [Path(f).stem for _, f in items(s)] for s in SETS}

    def arr(image_set, method, m):
        return np.array([vals[(image_set, method, m, s)] for s in samples[image_set]])

    def paired(a, b):
        ok = ~(np.isnan(a) | np.isnan(b))
        d = a[ok] - b[ok]
        p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
        return d.mean(), d.std(ddof=1) / len(d) ** 0.5, p, len(d)

    table, tests = [], []
    md = [f"# 学習画像と取り分けの画像での精製の段階（n = {n}、乱数 0、太さ 5.0、CPU で生成）", "",
          "学習画像 120 枚（`lists/train120.txt`、各クラスで最初の 1,200 枚から 10 枚・追加の 1,800 枚から 10 枚、"
          f"乱数 {SELECT_SEED}）と、取り分けの 120 枚（`opt120.txt`）。生徒は (iii) 500・(ii) 500 の拡散の出力を 1 本ずつ引き、"
          "同じ出力に (iii) 500・F1、(ii) 500・F1cs の精製を通した。教師は、学習画像では学習に使った npz の SVG、"
          "取り分けの画像では最終の評価と同じ（V2 は opt_compare の実行、ControlSketch は npz の SVG）。"
          "R_elem の参照は、どちらの組も各画像の最適化の実行の meta.json と SAM 3 のマスクから同じ手順で作った。"
          "R_elem は構成要素の輪郭が 30 画素未満しか残らない画像では定義されず、その画像は平均・比から除く。", "",
          "保持率 = 生徒の平均 ÷ その生徒の教師の平均（同じ画像の組）。", ""]
    for image_set in SETS:
        md += [f"## {NAMES[image_set]}", "", "| 手法 | " + " | ".join(METRICS) + " | R_elem の保持率 | R_out の保持率 |",
               "|---|" + "---|" * (len(METRICS) + 2)]
        for method in METHODS:
            row = {"n": n, "set": image_set, "method": method,
                   **{m: float(np.nanmean(arr(image_set, method, m))) for m in METRICS}}
            t = TEACHER_OF.get(method)
            row["ret_R_elem"] = retention(arr(image_set, method, "R_elem"), arr(image_set, t, "R_elem")) if t else 1.0
            row["ret_R_out"] = retention(arr(image_set, method, "R_out"), arr(image_set, t, "R_out")) if t else 1.0
            row["n_elem_defined"] = int(np.sum(~np.isnan(arr(image_set, method, "R_elem"))))
            table.append(row)
            md.append(f"| {NAMES[method]} | " + " | ".join(f"{row[m]:.3f}" for m in METRICS) +
                      f" | {row['ret_R_elem']:.2f} | {row['ret_R_out']:.2f} |")
        md += ["", "差（1 枚ごとの差の平均 ± SE、Wilcoxon p）", "", "| 差 | " + " | ".join(METRICS) + " |",
               "|---|" + "---|" * len(METRICS)]
        pairs = [(f"{NAMES[s]} − {NAMES[TEACHER_OF[s]]}", s, TEACHER_OF[s]) for s in STUDENTS]
        pairs += [(f"{NAMES[a]} − {NAMES[b]}", a, b) for a, b in
                  (("iii500", "raw_iii500"), ("F1", "raw_iii500"), ("F1", "iii500"),
                   ("ii500", "raw_ii500"), ("F1cs", "raw_ii500"), ("F1cs", "ii500"))]
        for label, a, b in pairs:
            cells = []
            for m in METRICS:
                mean, se, p, k = paired(arr(image_set, a, m), arr(image_set, b, m))
                tests.append({"n": n, "set": image_set, "pair": f"{a} - {b}", "metric": m, "diff": mean, "se": se,
                              "p": p, "images": k})
                cells.append(f"{mean:+.3f} ± {se:.3f} ({p:.1g})")
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## 学習画像 − 取り分けの画像", "",
           "保持率の差は、各組の画像を引き直す bootstrap（10,000 回、乱数 0）の 95 % 区間。"
           "「生徒 − 教師」の差は、1 枚ごとの差を 2 つの組で比べる（画像が違うので対応なし、Mann–Whitney U の両側の p）。", "",
           "| 生徒 | R_elem の保持率 学習 / 取り分け | 差（95 % 区間） | R_elem の生徒 − 教師 学習 / 取り分け | p |",
           "|---|---|---|---|---|"]
    for s in STUDENTS:
        t = TEACHER_OF[s]
        st_, tt = arr("train", s, "R_elem"), arr("train", t, "R_elem")
        sh, th = arr("heldout", s, "R_elem"), arr("heldout", t, "R_elem")
        ra, rb = retention(st_, tt), retention(sh, th)
        lo, hi = bootstrap_ratio_diff(st_, tt, sh, th)
        da, db = st_ - tt, sh - th
        da, db = da[~np.isnan(da)], db[~np.isnan(db)]
        p = float(mannwhitneyu(da, db).pvalue)
        tests.append({"n": n, "set": "train-heldout", "pair": f"{s} - {t}", "metric": "R_elem",
                      "diff": float(da.mean() - db.mean()), "se": float("nan"), "p": p, "images": f"{len(da)}/{len(db)}"})
        md.append(f"| {NAMES[s]} | {ra:.2f} / {rb:.2f} | {ra - rb:+.2f}（{lo:+.2f}〜{hi:+.2f}） | "
                  f"{da.mean():+.3f} / {db.mean():+.3f} | {p:.1g} |")
    md.append("")
    for name, rs in ((f"table_n{n}.csv", table), (f"tests_n{n}.csv", tests)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    (OUT / f"report_n{n}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    args = sys.argv[1:]
    cmds = {"select": select, "check": check, "refs": refs, "gen": gen, "teachers": teachers, "score": score,
            "report": report}
    if not args or args[0] not in cmds:
        raise SystemExit(__doc__)
    sys.path.insert(0, str(REPO / "tools"))
    OUT.mkdir(parents=True, exist_ok=True)
    if args[0] in ("gen", "teachers", "score", "report"):
        n = int(args[1])
        if n not in (16, 24, 32):
            raise SystemExit("n is 16, 24 or 32")
        return cmds[args[0]](n)
    return cmds[args[0]]()


if __name__ == "__main__":
    sys.exit(main())
