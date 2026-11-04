"""Summarise outputs/tangle_check/measure/*.jsonl into tables (CSV + Markdown).

Usage: python tools/tangle_summary.py [measure_dir] [out_prefix]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/tangle_check/measure"
PREFIX = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs/tangle_check/summary"
CLASSES = ["bird", "cat", "dog", "elephant", "fish", "lion"]


def load(method, n):
    rows = {}
    for line in open(MD / f"{method}_n{n}.jsonl"):
        r = json.loads(line)
        rows[(r["cls"], r["sample"])] = r  # last wins
    return list(rows.values())


def stats(rows, d):
    S = sum(r["n_strokes"] for r in rows)
    k = f"d{d}"
    out = dict(images=len(rows), strokes=S,
               a_strokes=sum(r[k]["straddle"] for r in rows) / S,
               a_images=sum(r[k]["straddle"] > 0 for r in rows) / len(rows),
               multi_images=sum(bool(r["multi_elements"]) for r in rows) / len(rows))
    if "move_other_element" in rows[0][k]:
        for key in ("move_other_element", "move_other_instance", "move_unassigned"):
            out[key + "_strokes"] = sum(r[k][key] for r in rows) / S
            out[key + "_images"] = sum(r[k][key] > 0 for r in rows) / len(rows)
    return out


def main():
    table = []
    for d in (4, 6, 8):
        for n in (16, 24, 32):
            data = {m: load(m, n) for m in ("v2", "cs")}
            for cls in CLASSES + ["all"]:
                for m in ("v2", "cs"):
                    rows = [r for r in data[m] if cls == "all" or r["cls"] == cls]
                    table.append(dict(d=d, n=n, cls=cls, method=m, **stats(rows, d)))
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(f"{PREFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    pct = lambda v: "" if v is None else f"{100 * v:.1f}"  # noqa: E731
    md = []
    for d in (4, 6, 8):
        md.append(f"\n### d = {d} px（(a) の割合：ストローク % / 1 本以上ある画像 %）\n")
        md.append("| クラス | n | V2 (a) ストローク | V2 (a) 画像 | CS (a) ストローク | CS (a) 画像 | "
                  "V2 (b) 別要素 ストローク | V2 (b) 別要素 画像 | V2 (b) 別インスタンス ストローク | "
                  "V2 (b) 別インスタンス 画像 | V2 未割当 ストローク |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for cls in CLASSES + ["all"]:
            for n in (16, 24, 32):
                v = next(r for r in table if r["d"] == d and r["n"] == n and r["cls"] == cls and r["method"] == "v2")
                c = next(r for r in table if r["d"] == d and r["n"] == n and r["cls"] == cls and r["method"] == "cs")
                md.append(f"| {cls} | {n} | {pct(v['a_strokes'])} | {pct(v['a_images'])} | {pct(c['a_strokes'])} | "
                          f"{pct(c['a_images'])} | {pct(v['move_other_element_strokes'])} | "
                          f"{pct(v['move_other_element_images'])} | {pct(v['move_other_instance_strokes'])} | "
                          f"{pct(v['move_other_instance_images'])} | {pct(v['move_unassigned_strokes'])} |")
    Path(f"{PREFIX}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
