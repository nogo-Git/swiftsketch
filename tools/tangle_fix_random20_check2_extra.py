"""Task 8, human check 2: per-class corrected values (reference) and the human notes.

Per class, the corrected real tangles per image use the method-wide rates of
summarize_check (the human check has too few strokes per class for class rates):
    C_class = (n_T(class) * p_T + n_A(class) * p_A) / images of the class
Also the class-specific shares from the check itself (few strokes, reference only), and
for the human notes containing 別の足 or 不自然な線: method and Claude label.

Usage: python tools/tangle_fix_random20_check2_extra.py FILLED_CSV HUMAN_CSV
Writes outputs/tangle_fix/analysis/blind_random20/human_check2/summary_check_extra.md
"""

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B20 = ROOT / "outputs/tangle_fix/analysis/blind_random20"
H = B20 / "human_check2"
METHODS = ["v2", "cs"]
CLASSES = ["cat", "dog", "elephant", "lion"]


def main(filled, human):
    J = {r["id"]: r for r in csv.DictReader(open(filled, encoding="utf-8"))}
    K = list(csv.DictReader(open(B20 / "KEY_d640.csv", encoding="utf-8")))
    HK = list(csv.DictReader(open(H / "KEY_check.csv", encoding="utf-8")))
    Hr = {r["id"]: r for r in csv.DictReader(open(human, encoding="utf-8"))}
    rate = {}
    for m in METHODS:
        for lab in "TAL":
            kk = [k for k in HK if k["method"] == m and k["claude"] == lab]
            rate[(m, lab)] = sum(Hr[k["id"]]["judgement"] == "T" for k in kk) / len(kk) if kk else 0.0
    md = ["## クラス別の補正後の本物の絡まり（本/画像、参考）\n",
          "割合は手法全体のもの（Claude の T・A のうち人が T とした割合）を使う。\n",
          "| クラス | V2：Claude の T | V2：補正後 | CS：Claude の T | CS：補正後 | 差（補正後） | 確認した線のうち人 T（V2 / CS） |",
          "|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        imgs = len({k["sample"] for k in K if k["cls"] == cls})
        vals, raw, chk = {}, {}, {}
        for m in METHODS:
            c = Counter(J[k["id"]]["judgement"] for k in K if k["cls"] == cls and k["method"] == m)
            raw[m] = c["T"] / imgs
            vals[m] = (c["T"] * rate[(m, "T")] + c["A"] * rate[(m, "A")]) / imgs
            kk = [k for k in HK if k["cls"] == cls and k["method"] == m and k["claude"] in "TA"]
            chk[m] = f"{sum(Hr[k['id']]['judgement'] == 'T' for k in kk)}/{len(kk)}"
        md.append(f"| {cls} | {raw['v2']:.2f} | {vals['v2']:.2f} | {raw['cs']:.2f} | {vals['cs']:.2f} | "
                  f"{vals['v2'] - vals['cs']:+.2f} | {chk['v2']} / {chk['cs']} |")
    md += ["\n## 人の note（「別の足」「不自然な線」）の内訳\n", "| note | 手法 | Claude の判定 | 本数 |", "|---|---|---|---|"]
    for word in ("別の足", "不自然な線"):
        c = Counter((k["method"], k["claude"]) for k in HK if word in Hr[k["id"]]["note"])
        for (m, lab), n in sorted(c.items()):
            md.append(f"| {word} | {m} | {lab} | {n} |")
    (H / "summary_check_extra.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
