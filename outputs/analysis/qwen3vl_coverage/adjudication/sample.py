"""Stratified sample of 100 representation disagreements, blinded.

Writes (prints nothing about methods or judgements):
    blind/item_XXX.png       the sketch, renamed
    blind_items.csv          item, element                (what the judge sees)
    mapping_SEALED.csv       item -> run, image, judgements (opened only after judging)
"""
import csv, random, shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

random.seed(20261005)
A = Path("outputs/analysis/qwen3vl_coverage")
OUT = Path(__file__).parent
sketch = {(r["method"], r["n"], r["seed"], r["sample_id"]): r["sketch"] for r in csv.DictReader(open(A / "per_sketch.csv"))}
dis = [r for r in csv.DictReader(open(A / "element_judgements.csv")) if r["rep_q25"] != r["rep_q3"]]
cells = defaultdict(lambda: defaultdict(list))
for r in dis:
    cells[(r["method"], r["n"])][r["sample_id"].rsplit("_", 1)[0]].append(r)
cell_keys = sorted(cells)
quota = dict(zip(random.sample(cell_keys, len(cell_keys)), [17, 17, 17, 17, 16, 16]))
picked, used_sketch = [], set()
for cell in cell_keys:
    classes = sorted(cells[cell])
    order = random.sample(classes, len(classes))
    per_class = {c: quota[cell] // len(classes) for c in classes}
    for c in order[: quota[cell] - sum(per_class.values())]:
        per_class[c] += 1
    for c in classes:
        pool = random.sample(cells[cell][c], len(cells[cell][c]))
        # prefer distinct sketches
        pool.sort(key=lambda r: (r["method"], r["n"], r["seed"], r["sample_id"]) in used_sketch)
        take = pool[: per_class[c]]
        assert len(take) == per_class[c], (cell, c)
        for r in take:
            used_sketch.add((r["method"], r["n"], r["seed"], r["sample_id"]))
        picked += take
random.shuffle(picked)
(OUT / "blind").mkdir(exist_ok=True)
with open(OUT / "blind_items.csv", "w", newline="") as fb, open(OUT / "mapping_SEALED.csv", "w", newline="") as fm:
    wb = csv.writer(fb); wb.writerow(["item", "element"])
    wm = csv.writer(fm); wm.writerow(["item", "method", "n", "seed", "sample_id", "element", "rep_q25", "rep_q3", "vis_q25", "vis_q3", "sketch"])
    for i, r in enumerate(picked, 1):
        item = f"item_{i:03d}"
        src = sketch[(r["method"], r["n"], r["seed"], r["sample_id"])]
        Image.open(src).convert("RGB").save(OUT / "blind" / f"{item}.png")  # re-encode: no metadata
        wb.writerow([item, r["element"]])
        wm.writerow([item, r["method"], r["n"], r["seed"], r["sample_id"], r["element"], r["rep_q25"], r["rep_q3"], r["vis_q25"], r["vis_q3"], src])
print("items:", len(picked))
