"""Compare table-uniform's initial allocation with C2's, per image, n = 16 and 32.

table-uniform: outputs/table_uniform/init_check/n<n>/<sample>.json
               (tools/table_uniform_init_check.py)
C2:            meta.json effective_parts of outputs/review_c2c3/runs/C2_n16_s0 and
               outputs/review_c2c3/c2_n32/runs/C2_n32_s0

    removed  elements C2 used that table-uniform does not (the Qwen-only ones)
    moved    strokes table-uniform gives to a different element than C2,
             sum over elements of max(TU - C2, 0), as in compare_c2_allocation.py

Writes outputs/table_uniform/allocation/allocation_vs_c2_n<n>.csv and summary.txt.
"""

import collections
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TU = REPO / "outputs/table_uniform"
C2_ROOTS = {16: REPO / "outputs/review_c2c3/runs/C2_n16_s0",
            32: REPO / "outputs/review_c2c3/c2_n32/runs/C2_n32_s0"}


def c2_rows(n, cls, sample):
    metas = sorted((C2_ROOTS[n] / cls / sample).glob("*/meta.json"))
    if len(metas) != 1:
        raise FileNotFoundError(f"C2 n{n} {sample}: {len(metas)} meta.json")
    return json.loads(metas[0].read_text(encoding="utf-8"))["effective_parts"]


def fmt(alloc):
    return "|".join(f"{k}:{v}" for k, v in alloc.items())


def main():
    out_dir = TU / "allocation"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for n in (16, 32):
        rows, removed_all = [], collections.Counter()
        for path in sorted((TU / f"init_check/n{n}").glob("*.json")):
            tu = json.loads(path.read_text(encoding="utf-8"))
            c2 = c2_rows(n, tu["class"], tu["sample"])
            tu_alloc = {r["name"]: r["n_strokes"] for r in tu["effective_parts"] if r["name"] != "outline"}
            c2_alloc = {r["name"]: r["n_strokes"] for r in c2 if r["name"] != "outline"}
            c2_w = {r["name"]: r["weight"] for r in c2 if r["name"] != "outline"}
            removed = [e for e in c2_alloc if e not in tu_alloc]
            added = [e for e in tu_alloc if e not in c2_alloc]
            elements = list(dict.fromkeys(list(c2_alloc) + list(tu_alloc)))
            moved = sum(max(tu_alloc.get(e, 0) - c2_alloc.get(e, 0), 0) for e in elements)
            outline_tu = next(r["n_strokes"] for r in tu["effective_parts"] if r["name"] == "outline")
            outline_c2 = next(r["n_strokes"] for r in c2 if r["name"] == "outline")
            for e in removed:
                removed_all[(tu["class"], e)] += 1
            rows.append({
                "image": tu["sample"], "class": tu["class"], "K_C2": len(c2_alloc), "K_TU": tu["K"],
                "outline_C2": outline_c2, "outline_TU": outline_tu,
                "removed": "|".join(f"{e}({c2_alloc[e]} strokes, w={c2_w[e]:.4f})" for e in removed),
                "added": "|".join(added), "differs": moved > 0 or outline_tu != outline_c2, "moved": moved,
                "missing_masks": "|".join(tu["missing_masks"]),
                "C2": fmt(c2_alloc), "TU": fmt(tu_alloc),
            })
        with (out_dir / f"allocation_vs_c2_n{n}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        differ = [r for r in rows if r["differs"]]
        hist = collections.Counter(r["moved"] for r in rows)
        lines += [
            f"n = {n}: {len(rows)} images",
            f"  images with a removed (Qwen-only) element: {sum(bool(r['removed']) for r in rows)}",
            f"  removed elements (class/element: images): "
            + ", ".join(f"{c}/{e}: {k}" for (c, e), k in sorted(removed_all.items())),
            f"  images with an element C2 lacks: {sum(bool(r['added']) for r in rows)}",
            f"  images with missing masks: {sum(bool(r['missing_masks']) for r in rows)}",
            f"  images whose allocation differs: {len(differ)} / {len(rows)}",
            f"  strokes moved per image: mean {sum(r['moved'] for r in rows) / len(rows):.2f}, "
            f"over the differing ones {sum(r['moved'] for r in differ) / max(len(differ), 1):.2f}, "
            f"max {max(r['moved'] for r in rows)}, total {sum(r['moved'] for r in rows)}",
            "  histogram of moved: " + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)),
            f"  K: C2 mean {sum(r['K_C2'] for r in rows) / len(rows):.2f}, TU mean {sum(r['K_TU'] for r in rows) / len(rows):.2f}",
            "",
        ]
    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
