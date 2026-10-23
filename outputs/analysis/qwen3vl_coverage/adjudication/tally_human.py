"""Tally a human rater's judgements against Qwen2.5, Qwen3 and Claude.

Usage (any Python 3.9+, no third-party packages):
    python tally_human.py human_judgements.csv

The CSV is what human_sheet.html saves: item holds h_XXX numbers, mapped back
to item_XXX through human_item_map_SEALED.csv. The CSV needs columns item and judgement (1/0, or 描かれている/描かれていない,
yes/no); extra columns are ignored. Every item in blind_items.csv must appear
once and its element, if given, must match. Unanswered items are reported and
left out of the counts. Writes human_joined.csv next to this script.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# item_XXX quoted with Claude's/the models' calls in the earlier report:
# 7 examples and 5 borderline items.
DISCLOSED = {f"item_{n:03d}" for n in (15, 81, 54, 56, 4, 62, 25, 19, 49, 76, 95, 29)}
VALUES = {"1": 1, "0": 0, "描かれている": 1, "描かれていない": 0, "yes": 1, "no": 0,
          "true": 1, "false": 0}


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    agree = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (agree - expected) / (1 - expected) if expected < 1 else float("nan")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    to_item = {r["human_item"]: r["item"] for r in read(HERE / "human_item_map_SEALED.csv")}
    blind = {r["item"]: r["element"] for r in read(HERE / "blind_items.csv")}
    human_rows = read(sys.argv[1])
    if not human_rows or "item" not in human_rows[0] or "judgement" not in human_rows[0]:
        sys.exit("CSV must have columns item and judgement")
    human, unanswered = {}, []
    for row in human_rows:
        item = to_item.get(row["item"].strip())
        if item not in blind:
            sys.exit(f"unknown item: {row['item']}")
        if item in human or item in unanswered:
            sys.exit(f"duplicate item: {item}")
        element = (row.get("element") or "").strip()
        if element and element != blind[item]:
            sys.exit(f"{item}: element {element!r} does not match {blind[item]!r}")
        value = row["judgement"].strip().lower()
        if not value:
            unanswered.append(item)
            continue
        if value not in VALUES:
            sys.exit(f"{item}: cannot read judgement {row['judgement']!r}")
        human[item] = VALUES[value]
    missing = sorted(set(blind) - set(human) - set(unanswered))
    if missing:
        sys.exit(f"{len(missing)} items missing from the CSV, e.g. {missing[:5]}")

    mapping = {r["item"]: r for r in read(HERE / "mapping_SEALED.csv")}
    claude = {r["item"]: int(r["mine"]) for r in read(HERE / "my_judgements_final.csv")}
    items = sorted(human)
    judges = {"Qwen2.5": {i: int(mapping[i]["rep_q25"]) for i in items},
              "Qwen3": {i: int(mapping[i]["rep_q3"]) for i in items},
              "Claude": {i: claude[i] for i in items}}

    print(f"answered {len(items)} / {len(blind)}" + (f"  (unanswered: {', '.join(sorted(unanswered))})" if unanswered else ""))
    print(f"human judged 'drawn' on {sum(human.values())} items\n")
    print(f"{'agreement with':16s} {'count':>9s} {'rate':>7s} {'kappa':>7s}")
    for name, calls in judges.items():
        count = sum(human[i] == calls[i] for i in items)
        k = kappa([(human[i], calls[i]) for i in items])
        print(f"{name:16s} {count:4d}/{len(items):<4d} {count / len(items):7.3f} {k:7.3f}")

    print("\nby which model said 'drawn':")
    for label, key in (("only Qwen3 = 1", "1"), ("only Qwen2.5 = 1", "0")):
        sub = [i for i in items if mapping[i]["rep_q3"] == key]
        counts = {n: sum(human[i] == judges[n][i] for i in sub) for n in judges}
        print(f"  {label:18s} n={len(sub):3d}  " + "  ".join(f"{n} {c}" for n, c in counts.items()))
    print("\nby method:")
    for method in sorted({mapping[i]["method"] for i in items}):
        sub = [i for i in items if mapping[i]["method"] == method]
        counts = {n: sum(human[i] == judges[n][i] for i in sub) for n in judges}
        print(f"  {method:18s} n={len(sub):3d}  " + "  ".join(f"{n} {c}" for n, c in counts.items()))
    sub = [i for i in items if i not in DISCLOSED]
    print(f"\nexcluding the {len(set(items) & DISCLOSED)} items quoted with judgements in the earlier report:")
    for name, calls in judges.items():
        count = sum(human[i] == calls[i] for i in sub)
        print(f"  {name:14s} {count:4d}/{len(sub):<4d} {count / len(sub):7.3f}")
    pattern = Counter((human[i], judges["Claude"][i]) for i in items)
    print(f"\nhuman vs Claude: both 1 {pattern[(1, 1)]}, human only {pattern[(1, 0)]}, "
          f"Claude only {pattern[(0, 1)]}, both 0 {pattern[(0, 0)]}")

    out = HERE / "human_joined.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["human_item", "item", "method", "n", "seed", "sample_id", "element",
                         "human", "qwen25", "qwen3", "claude"])
        for i in sorted(blind):
            m = mapping[i]
            writer.writerow([{v: k for k, v in to_item.items()}[i], i, m["method"], m["n"], m["seed"], m["sample_id"], m["element"],
                             human.get(i, ""), m["rep_q25"], m["rep_q3"], claude[i]])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
