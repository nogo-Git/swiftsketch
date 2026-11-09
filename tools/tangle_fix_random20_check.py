"""Task 8, continued: extra tables and a stratified human check of Claude's judgements.

  python tools/tangle_fix_random20_check.py extras FILLED_CSV
      Per method and class the T/L/A counts and shares, and the strokes whose note
      contains 別の (別の脚 / 別の部位), per method. -> blind_random20/summary_extras.md
  python tools/tangle_fix_random20_check.py make_check FILLED_CSV
      Per method (v2, cs): N_T = 30 strokes Claude judged T (all if fewer), N_A = 15 judged
      A, N_L = 15 judged L, drawn with numpy default_rng(20261109); all shuffled (same rng)
      and numbered f001...; the human sees only the id and the class (no method, no
      Claude judgement, no original id). 4 panels per stroke as tangle_fix_random20
      make_human_check (whole, zoom x2, zoom + part contours, zoom + start/end), 4 strokes
      per page. -> blind_random20/human_check2/for_judge/ (PNGs, judge_check.csv,
      README_human.md), KEY_check.csv outside it, for_judge_check.zip (no key).
  python tools/tangle_fix_random20_check.py summarize_check FILLED_CSV HUMAN_CSV
      Per method: share of Claude's T that the human judged T (p_T), share of A judged T
      (p_A) and of L judged T (p_L); corrected real tangles per image
        C = (n_T * p_T + n_A * p_A) / images       (and C+L adding n_L * p_L),
      where n_X is the number of strokes Claude judged X for the method; V2 - ControlSketch
      of C with a 95% interval from a two-level bootstrap (images, and the check samples
      within each method x Claude-label stratum; 10,000 resamples).
      -> blind_random20/human_check2/summary_check.md
"""

from __future__ import annotations

import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tangle_fix_random20 as R  # noqa: E402
from tangle_fix_blind_all import font  # noqa: E402

OUT = R.OUT
H = OUT / "human_check2"
HF = H / "for_judge"
SEED = 20261109
QUOTA = {"T": 30, "A": 15, "L": 15}
B = 10000


def load(filled):
    J = {r["id"]: r for r in csv.DictReader(open(filled, encoding="utf-8"))}
    K = list(csv.DictReader(open(OUT / "KEY_d640.csv", encoding="utf-8")))
    return J, K


def extras(filled):
    J, K = load(filled)
    md = ["## 手法・クラス別の T・L・A（本数と割合）\n", "| 手法 | クラス | T | L | A | T の割合 | A の割合 |", "|---|---|---|---|---|---|---|"]
    for m in R.METHODS:
        for cls in R.CLASSES + ["全体"]:
            kk = [k for k in K if k["method"] == m and (cls == "全体" or k["cls"] == cls)]
            c = Counter(J[k["id"]]["judgement"] for k in kk)
            n = len(kk)
            md.append(f"| {m} | {cls} | {c['T']} | {c['L']} | {c['A']} | {100 * c['T'] / n:.0f}% | {100 * c['A'] / n:.0f}% |")
    md += ["\n## note に「別の」とある線\n", "| 手法 | 別の脚 | 別の部位 | 合計 | その判定 |", "|---|---|---|---|---|"]
    for m in R.METHODS:
        kk = [k for k in K if k["method"] == m and "別の" in J[k["id"]]["note"]]
        leg = sum("別の脚" in J[k["id"]]["note"] for k in kk)
        part = sum("別の部位" in J[k["id"]]["note"] for k in kk)
        c = Counter(J[k["id"]]["judgement"] for k in kk)
        md.append(f"| {m} | {leg} | {part} | {len(kk)} | " + "・".join(f"{a} {c[a]}" for a in "TLA" if c[a]) + " |")
    (OUT / "summary_extras.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def make_check(filled):
    J, K = load(filled)
    rng = np.random.default_rng(SEED)
    items = []
    for m in R.METHODS:
        for lab, q in QUOTA.items():
            pool = [k for k in K if k["method"] == m and J[k["id"]]["judgement"] == lab]
            pick = sorted(rng.choice(len(pool), size=min(q, len(pool)), replace=False))
            items += [(lab, pool[i]) for i in pick]
    order = rng.permutation(len(items))
    HF.mkdir(parents=True, exist_ok=True)
    key, judge, rows = [], [], []
    TT = 360
    for j, i in enumerate(order, 1):
        lab, k = items[i]
        fid = f"f{j:03d}"
        key.append(dict(id=fid, claude=lab, d_id=k["id"], method=k["method"], cls=k["cls"], sample=k["sample"],
                        stroke=k["stroke"], r2=k["r2"], claude_note=J[k["id"]]["note"]))
        judge.append(dict(id=fid, cls=k["cls"], judgement="", note=""))
        ps = R.human_panels(k["cls"], k["sample"], k["method"], int(k["stroke"]))
        row = Image.new("RGB", (4 * TT + 30, TT + 30), "white")
        for q, p in enumerate(ps):
            row.paste(p, (q * (TT + 10), 30))
        ImageDraw.Draw(row).text((4, 6), f"{fid}  {k['cls']}", fill=(0, 0, 0), font=font(16))
        rows.append(row)
    per = 4
    n_pages = (len(rows) + per - 1) // per
    for p in range(n_pages):
        page = Image.new("RGB", (4 * TT + 30, 40 + (TT + 30) * per), "white")
        for r, im in enumerate(rows[p * per:(p + 1) * per]):
            page.paste(im, (0, 40 + r * (TT + 30)))
        ImageDraw.Draw(page).text((4, 8), f"page {p + 1} / {n_pages}   1 whole | 2 zoom (bbox x2) | 3 zoom + part contours | "
                                          "4 zoom + start (circle) / end (triangle)", fill=(0, 0, 0), font=font(16))
        page.save(HF / f"page{p + 1:02d}.png")
    with open(HF / "judge_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "cls", "judgement", "note"])
        w.writeheader()
        w.writerows(judge)
    (HF / "README_human.md").write_text(R.README_HUMAN.replace("judge_human.csv", "judge_check.csv"), encoding="utf-8")
    with open(H / "KEY_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(key[0]))
        w.writeheader()
        w.writerows(key)
    with zipfile.ZipFile(H / "for_judge_check.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HF.iterdir()):
            z.write(p, f"for_judge/{p.name}")
    counts = Counter((lab, k["method"]) for lab, k in items)
    print(f"strokes {len(items)} " + ", ".join(f"{m} {lab} {counts[(lab, m)]}" for m in R.METHODS for lab in QUOTA)
          + f", pages {n_pages}")


def summarize_check(filled, human):
    J, K = load(filled)
    HK = list(csv.DictReader(open(H / "KEY_check.csv", encoding="utf-8")))
    Hj = {r["id"]: r["judgement"].strip().upper() for r in csv.DictReader(open(human, encoding="utf-8"))}
    missing = [k["id"] for k in HK if Hj.get(k["id"], "") not in ("T", "L", "A")]
    imgs = sorted({k["sample"] for k in K})
    n_img = len(imgs)
    # per image counts of Claude labels per method
    cnt = {(m, s): Counter() for m in R.METHODS for s in imgs}
    for k in K:
        cnt[(k["method"], k["sample"])][J[k["id"]]["judgement"]] += 1
    # human outcome per stratum (method, claude label): array of 1 (human T) / 0
    strata = {(m, lab): np.array([Hj.get(k["id"]) == "T" for k in HK if k["method"] == m and k["claude"] == lab], float)
              for m in R.METHODS for lab in "TAL"}
    md = [f"人の判定：{human}（未判定 {len(missing)} 本）\n",
          "## 人の判定（Claude の判定ごと）\n", "| 手法 | Claude | 本数 | 人 T | 人 L | 人 A | 人も T の割合 |", "|---|---|---|---|---|---|---|"]
    for m in R.METHODS:
        for lab in "TAL":
            kk = [k for k in HK if k["method"] == m and k["claude"] == lab]
            c = Counter(Hj.get(k["id"]) for k in kk)
            md.append(f"| {m} | {lab} | {len(kk)} | {c['T']} | {c['L']} | {c['A']} | "
                      f"{100 * c['T'] / max(len(kk), 1):.0f}% |")

    def corrected(m, rates, sample_idx=None, with_l=False):
        s_list = imgs if sample_idx is None else [imgs[i] for i in sample_idx]
        tot = sum(cnt[(m, s)]["T"] * rates[(m, "T")] + cnt[(m, s)]["A"] * rates[(m, "A")]
                  + (cnt[(m, s)]["L"] * rates[(m, "L")] if with_l else 0) for s in s_list)
        return tot / len(s_list)

    rates = {key: (v.mean() if len(v) else 0.0) for key, v in strata.items()}
    rng = np.random.default_rng(SEED)
    md += ["\n## 補正した本物の絡まり（本/画像）\n",
           "C = (Claude の T の本数 × 人も T の割合 + Claude の A の本数 × A のうち人が T の割合) / 画像数。"
           "C+L は Claude の L のうち人が T とした割合も加えたもの。\n",
           "| 手法 | Claude の T 本/画像 | C | C+L |", "|---|---|---|---|"]
    for m in R.METHODS:
        md.append(f"| {m} | {sum(cnt[(m, s)]['T'] for s in imgs) / n_img:.2f} | {corrected(m, rates):.2f} | "
                  f"{corrected(m, rates, with_l=True):.2f} |")
    for with_l, name in ((False, "C"), (True, "C+L")):
        diffs = []
        for _ in range(B):
            idx = rng.integers(0, n_img, n_img)
            rb = {key: (v[rng.integers(0, len(v), len(v))].mean() if len(v) else 0.0) for key, v in strata.items()}
            diffs.append(corrected("v2", rb, idx, with_l) - corrected("cs", rb, idx, with_l))
        d0 = corrected("v2", rates, with_l=with_l) - corrected("cs", rates, with_l=with_l)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        md.append(f"\nV2 − ControlSketch（{name}）：{d0:+.2f}（95% 区間 [{lo:+.2f}, {hi:+.2f}]、画像と確認の標本の二段のブートストラップ）")
    H.mkdir(parents=True, exist_ok=True)
    (H / "summary_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extras":
        extras(sys.argv[2])
    elif cmd == "make_check":
        make_check(sys.argv[2])
    elif cmd == "summarize_check":
        summarize_check(sys.argv[2], sys.argv[3])
