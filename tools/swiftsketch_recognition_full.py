"""The 300 class probabilities of the Recognition of the final evaluation, recomputed on the CPU.

Recognition (tools/swiftsketch_recognition.py) keeps only the right class's probability and
rank. This recomputes, with the same scorer (CLIPRecognitionScorer of ~/sketch/eval/
element_evaluator, openai/clip-vit-large-patch14, its prompts, the 300 CommonSketch classes,
one image at a time as score_details) on the CPU, the probabilities of all 300 classes of the
w5 sketches of the final evaluation: the 600 hold-out images x (iii), (ii), ref, (i), public x
3 seeds x n = 16 / 24 / 32, and V2 / ControlSketch of the 120 (seed 0).

    verify N         the first N images of 3 score files: recomputed vs saved probability and rank
    probs I K        the score files with index % K == I, each -> OUT/probs/<method>_s<seed>_n<n>.npz
                     (sample, class, prob [images, 300] float32, the saved probability and rank);
                     a file already there is skipped (resume); the differences to the saved
                     scores -> OUT/probs/verify_<...>.json
    report           OUT/report.md, top1.csv, groups.csv, drops.csv:
                     - the class that came first, top 10 per set, method, n, over the images
                       with p(right class) < 0.5 (the 3 seeds pooled)
                     - Recognition as saved, with the narrow and the broad group of near classes
                       added to the right class (diagnostic only), top-1, top-5
                     - teacher -> student on the 120 (V2 -> (iii), ControlSketch -> (ii)), per
                       image (student: mean of the 3 seeds): the drops, their difference, SE,
                       a bootstrap 95% interval, a sign-flip permutation p and Wilcoxon p

OUT = outputs/swiftsketch_eval/recognition_full (not committed).
Usage: OMP_NUM_THREADS=8 python tools/swiftsketch_recognition_full.py verify 20 | probs I K | report
       (the scorer needs the Qwen env: mysketch_env_qwen; report runs with either)
"""

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "outputs/swiftsketch_eval/final"
OUT = REPO / "outputs/swiftsketch_eval/recognition_full"
SELECTION = REPO / "outputs/opt_compare/selection.txt"
EVALUATOR = Path.home() / "sketch/eval/element_evaluator"
NS = (16, 24, 32)
SEEDS = (0, 1, 2)
MODELS = {"cond_iii": "(iii)", "cond_ii": "(ii)", "cond_ref": "参考", "cond_i": "(i)", "public": "公開"}
OPT = {"V2": "V2", "CS": "ControlSketch"}
NAMES = {**MODELS, **OPT}
# decided before looking at the classes that came first (the user's choice, 11/9)
NARROW = {"bird": ["owl", "parrot", "duck", "goose", "swan", "flamingo", "peacock", "penguin", "rooster"],
          "cat": ["tiger", "lion"], "lion": ["tiger", "cat"], "fish": ["shark", "seahorse"], "dog": [], "elephant": []}
BROAD = {"bird": ["owl", "parrot", "duck", "goose", "swan", "flamingo", "peacock", "penguin", "rooster"],
         "cat": ["tiger", "lion", "dog", "mouse", "squirrel", "rabbit"],
         "dog": ["cat", "lion", "sheep", "boar", "cow", "horse"],
         "lion": ["tiger", "cat", "dog"],
         "elephant": ["hippopotamus", "boar", "cow", "camel", "moose"],
         "fish": ["shark", "whale", "dolphin", "seahorse"]}
BOOT = 10000


def units():
    """[(method, seed, n, score csv)]"""
    out = [(m, s, n, FINAL / f"gen/{m}/heldout/s{s}/scores/n{n}_s{s}_w5_scores.csv") for m in MODELS for s in SEEDS for n in NS]
    return out + [(m, 0, n, FINAL / f"opt/{m}/scores/n{n}_s0_w5_scores.csv") for m in OPT for n in NS]


def scorer():
    sys.path.insert(0, str(EVALUATOR))
    import torch
    from scripts.evaluate import DEFAULT_COMMONSENSE_JSON
    from src.commonsense import load_element_database
    from src.recognition import CLIPRecognitionScorer

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    s = CLIPRecognitionScorer(list(load_element_database(str(DEFAULT_COMMONSENSE_JSON))), device="cpu")
    s._load()
    s._get_class_text_features()
    return s


def probabilities(s, path):
    """score_details up to the softmax, all 300"""
    import torch
    from PIL import Image
    from src.recognition.clip_classifier import _pooled_output

    inputs = s._processor(images=Image.open(path).convert("RGB"), return_tensors="pt").to(s.device)
    with torch.inference_mode():
        f = _pooled_output(s._model.get_image_features(**inputs))
        f = f / f.norm(dim=-1, keepdim=True)
        logits = (f @ s._get_class_text_features().T).squeeze(0) * s._model.logit_scale.exp()
        return logits.softmax(dim=-1).numpy()


def class_index(s, name):
    from src.recognition.clip_classifier import resolve_class_index

    return resolve_class_index(s.candidate_classes, name)


def compare(s, rows, prob):
    idx = [class_index(s, r["class_name"]) for r in rows]
    mine = prob[np.arange(len(rows)), idx]
    saved = np.array([float(r["recognition_score"]) for r in rows])
    rank = (prob > mine[:, None]).sum(1) + 1
    saved_rank = np.array([int(r["target_rank"]) for r in rows])
    return {"images": len(rows), "max_abs_diff": float(np.abs(mine - saved).max()),
            "mean_abs_diff": float(np.abs(mine - saved).mean()), "rank_mismatch": int((rank != saved_rank).sum()),
            "below_0.5_mismatch": int(((mine < 0.5) != (saved < 0.5)).sum())}


def verify(count):
    s = scorer()
    for m, seed, n, path in (units()[0], units()[len(MODELS) * 9 // 2], units()[-1]):
        rows = list(csv.DictReader(path.open()))[:count]
        t0 = time.time()
        prob = np.stack([probabilities(s, r["sketch_image"]) for r in rows])
        print(m, seed, n, compare(s, rows, prob), f"{(time.time() - t0) / len(rows):.3f} s/image", flush=True)
    return 0


def probs(index, k):
    s = scorer()
    (OUT / "probs").mkdir(parents=True, exist_ok=True)
    (OUT / "classes.json").write_text(json.dumps(s.candidate_classes))
    for i, (m, seed, n, path) in enumerate(units()):
        dest = OUT / "probs" / f"{m}_s{seed}_n{n}.npz"
        if i % k != index or dest.exists():
            continue
        rows = list(csv.DictReader(path.open()))
        t0 = time.time()
        prob = np.stack([probabilities(s, r["sketch_image"]) for r in rows]).astype(np.float32)
        check = compare(s, rows, prob)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, sample=[r["sample_id"] for r in rows], cls=[r["class_name"] for r in rows], prob=prob,
                            saved_prob=[float(r["recognition_score"]) for r in rows],
                            saved_rank=[int(r["target_rank"]) for r in rows])
        os.replace(tmp, dest)
        (OUT / "probs" / f"verify_{dest.stem}.json").write_text(json.dumps(check))
        print(f"{time.strftime('%m-%d %H:%M:%S')} {dest.name} {len(rows)} images {time.time() - t0:.0f} s {check}", flush=True)
    return 0


def load():
    classes = json.loads((OUT / "classes.json").read_text())
    at = {c: i for i, c in enumerate(classes)}
    data = {}
    for m, seed, n, _ in units():
        z = np.load(OUT / "probs" / f"{m}_s{seed}_n{n}.npz")
        prob = z["prob"].astype(np.float64)
        right = np.array([at[c] for c in z["cls"]])
        rows = np.arange(len(right))
        p = prob[rows, right]
        group = lambda g: p + np.array([prob[i, [at[x] for x in g[c]]].sum() for i, c in enumerate(z["cls"])])  # noqa: E731
        data[(m, seed, n)] = {"sample": list(z["sample"]), "cls": list(z["cls"]), "p": p,
                              "top1": (prob.argmax(1) == right).astype(float),
                              "top5": ((prob > p[:, None]).sum(1) < 5).astype(float),
                              "narrow": group(NARROW), "broad": group(BROAD),
                              "first": [classes[j] for j in prob.argmax(1)]}
    return data


def per_image(data, m, n, key, keep):
    seeds = (0,) if m in OPT else SEEDS
    vals = []
    for s in seeds:
        d = data[(m, s, n)]
        vals.append({x: v for x, v in zip(d["sample"], d[key])})
    return np.array([np.mean([v[x] for v in vals]) for x in keep])


def report():
    data = load()
    opt120 = [Path(line.split()[1]).stem for line in SELECTION.read_text().splitlines() if line.strip()]
    heldout = data[("cond_iii", 0, 16)]["sample"]
    keys = ("p", "narrow", "broad", "top1", "top5")
    label = {"p": "Recognition", "narrow": "Rec 狭い組", "broad": "Rec 広い組", "top1": "top-1", "top5": "top-5"}
    md = ["# Recognition の内訳（w5、300 クラスの確率を CPU で再計算）", ""]
    checks = [json.loads(p.read_text()) for p in sorted((OUT / "probs").glob("verify_*.json"))]
    md += [f"保存済みとの一致：{sum(c['images'] for c in checks)} 枚、正解クラスの確率の差 最大 "
           f"{max(c['max_abs_diff'] for c in checks):.2e}（平均 {np.mean([c['mean_abs_diff'] for c in checks]):.1e}）、"
           f"順位の不一致 {sum(c['rank_mismatch'] for c in checks)} 枚、0.5 未満かどうかの不一致 "
           f"{sum(c['below_0.5_mismatch'] for c in checks)} 枚", "",
           "近いクラス（1 位のクラスを見る前に決めたもの、診断用）：",
           "狭い組 " + "；".join(f"{c}: {', '.join(v) or 'なし'}" for c, v in NARROW.items()),
           "広い組 " + "；".join(f"{c}: {', '.join(v)}" for c, v in BROAD.items()), ""]
    # values
    group_rows = []
    for set_name, keep, methods in (("heldout", heldout, MODELS), ("opt120", opt120, NAMES)):
        md += [f"## 値：{'取り分け 600 枚' if set_name == 'heldout' else '最適化との比較の 120 枚'}", "",
               "SwiftSketch は乱数 3 つの平均、V2・ControlSketch は乱数 0。", "",
               "| n | 手法 | " + " | ".join(label[k] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
        for n in NS:
            for m in methods:
                row = {"set": set_name, "n": n, "method": NAMES[m], **{k: per_image(data, m, n, k, keep).mean() for k in keys}}
                group_rows.append(row)
                md.append(f"| {n} | {NAMES[m]} | " + " | ".join(f"{row[k]:.3f}" for k in keys) + " |")
        md.append("")
    # first classes
    top_rows = []
    for set_name, keep, methods in (("heldout", set(heldout), MODELS), ("opt120", set(opt120), NAMES)):
        md += [f"## p(正解) < 0.5 の画像で 1 位になったクラス：{'取り分け 600 枚' if set_name == 'heldout' else '120 枚'}", "",
               "乱数 3 つをまとめて数えた割合（分母は p < 0.5 の画像）。「正解が 1 位」は正解クラスが 1 位だが確率 0.5 未満のもの。"
               "上位 10 は正解以外のクラスが 1 位になった組（1 位のクラス ← 正解クラス）、〔狭〕〔広〕はその正解クラスの近いクラスの組に入るもの。", "",
               "| n | 手法 | p<0.5 の数 | 正解が 1 位 | 狭い組が 1 位 | 広い組が 1 位 | ほかのクラスが 1 位 | 上位 10（1 位 ← 正解） |",
               "|---|---|---|---|---|---|---|---|"]
        for n in NS:
            for m in methods:
                firsts = []
                for s in ((0,) if m in OPT else SEEDS):
                    d = data[(m, s, n)]
                    firsts += [(c, f) for x, c, f, p in zip(d["sample"], d["cls"], d["first"], d["p"]) if x in keep and p < 0.5]
                total = len(firsts) or 1
                right = sum(f == c for c, f in firsts) / total
                narrow = sum(f in NARROW[c] for c, f in firsts) / total
                broad = sum(f in BROAD[c] for c, f in firsts) / total
                count = Counter((f, c) for c, f in firsts if f != c)
                cells = []
                for (f, c), k in count.most_common(10):
                    tag = "〔狭〕" if f in NARROW[c] else ("〔広〕" if f in BROAD[c] else "")
                    cells.append(f"{f}←{c}{tag} {k / total:.2f}")
                    top_rows.append({"set": set_name, "n": n, "method": NAMES[m], "first": f, "right_class": c, "count": k,
                                     "share": k / total, "group": tag.strip("〔〕")})
                if not firsts:
                    md.append(f"| {n} | {NAMES[m]} | 0 | - | - | - | - | - |")
                    continue
                md.append(f"| {n} | {NAMES[m]} | {len(firsts)} | {right:.2f} | {narrow:.2f} | {broad:.2f} | "
                          f"{1 - right - broad:.2f} | {', '.join(cells)} |")
        md.append("")
    # per class
    classes = list(BROAD)
    md += ["## クラスごと：取り分け 600 枚（各 100 枚）の Recognition と p(正解) < 0.5 の割合", "",
           "乱数 3 つの平均。", "", "| n | 手法 | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
    for n in NS:
        for m in MODELS:
            cells = []
            for c in classes:
                p = np.concatenate([data[(m, s, n)]["p"][np.array(data[(m, s, n)]["cls"]) == c] for s in SEEDS])
                cells.append(f"{p.mean():.2f} / {(p < 0.5).mean():.2f}")
            md.append(f"| {n} | {NAMES[m]} | " + " | ".join(cells) + " |")
    md.append("")
    # drops on the 120
    rng = np.random.default_rng(20261109)
    drop_rows = []
    md += ["## 教師から生徒への落ち幅（120 枚、1 枚ごと、生徒は乱数 3 つの平均）", "",
           "差の差 = (V2 → (iii)) − (ControlSketch → (ii))。負なら (iii) の落ち幅のほうが大きい。"
           "SE は 1 枚ごとの差の標準誤差、CI は 1 枚単位のブートストラップ（10,000 回）、"
           "p は符号反転の並べ替え検定（10,000 回、両側）と Wilcoxon（0 の差を除く）。", "",
           "| n | 指標 | V2 → (iii) | ControlSketch → (ii) | 差の差 ± SE | 95% CI | p（並べ替え） | p（Wilcoxon） |",
           "|---|---|---|---|---|---|---|---|"]
    from scipy.stats import wilcoxon
    for n in NS:
        for k in ("top1", "p", "narrow", "broad"):
            a = per_image(data, "cond_iii", n, k, opt120) - per_image(data, "V2", n, k, opt120)
            b = per_image(data, "cond_ii", n, k, opt120) - per_image(data, "CS", n, k, opt120)
            d = a - b
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)]
            flips = np.abs((rng.choice([-1.0, 1.0], (BOOT, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12
            perm = (flips.sum() + 1) / (BOOT + 1)
            wil = wilcoxon(d).pvalue if np.any(d) else 1.0
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row = {"n": n, "metric": label[k], "v2_to_iii": a.mean(), "cs_to_ii": b.mean(), "diff": d.mean(),
                   "se": d.std(ddof=1) / len(d) ** 0.5, "ci_lo": lo, "ci_hi": hi, "p_perm": perm, "p_wilcoxon": wil, "images": len(d)}
            drop_rows.append(row)
            md.append(f"| {n} | {label[k]} | {a.mean():+.3f} | {b.mean():+.3f} | {d.mean():+.3f} ± {row['se']:.3f} | "
                      f"[{lo:+.3f}, {hi:+.3f}] | {perm:.2g} | {wil:.2g} |")
    md.append("")
    for name, rows in (("groups.csv", group_rows), ("top1.csv", top_rows), ("drops.csv", drop_rows)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["verify"] and len(a) == 2:
        return verify(int(a[1]))
    if a[:1] == ["probs"] and len(a) == 3:
        return probs(int(a[1]), int(a[2]))
    if a == ["report"]:
        return report()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
