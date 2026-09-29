"""IoU of every element-mask pair per image; masks as the D0b runs saw them.

Retained elements come from the stage-1 D0b segmentation cache. Elements the
visual verification keeps away from the segmenter are segmented here once, with
the same SAM3 settings, so the existing duplicate_of verdicts can be checked.
"""
import csv, glob, itertools, json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path("/home/takei/sketch/swiftsketch"); CS = ROOT / "ControlSketch"
sys.path.insert(0, str(CS))
from element_targets import noun_phrase, load_noun_phrase_rules
from element_weight_table import load_mask_verification, EXCLUDED_STATUSES
from semantic_segmenter import SAM3SubprocessSegmenter

verification = load_mask_verification()
rules = load_noun_phrase_rules()
excluded = {}
for key, row in verification.items():
    if row.get("status") in EXCLUDED_STATUSES:
        cls, el = key.split("/"); excluded.setdefault(cls, []).append(el)
seg = SAM3SubprocessSegmenter(
    sam3_python="/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python",
    confidence_threshold=0.3, min_area_ratio=0.0002, max_masks_per_part=4,
    debug_dir=None, max_part_area_ratio=0.90, union_area_check=True)
rows = []
for run in sorted(glob.glob(str(CS / "output_stage1/D0b/*/*/*_D0b"))):
    run = Path(run); meta = json.loads((run / "meta.json").read_text())
    cls, img = meta["class"], meta["image_id"]
    a = np.load(CS / f"output_stage1/_semantic_cache/{meta['cache_hash']}/masks_{meta['segmentation_key']}.npz")
    masks = {str(n): (a[f"mask_{i:04d}"] > 0, "sent") for i, n in enumerate(a["names"])}
    extra = excluded.get(cls, [])
    if extra:
        cfg = np.load(run / "config.npy", allow_pickle=True).item()
        got, _ = seg.segment_parts_detailed(
            cfg["input_image"], extra, cfg["mask"], "",
            {e: noun_phrase(e, cls, rules) for e in extra})
        for e in extra:
            if e in got:
                masks[e] = (got[e].numpy() > 0, "excluded")
    for (x, (mx, sx)), (y, (my, sy)) in itertools.combinations(masks.items(), 2):
        inter = int((mx & my).sum()); union = int((mx | my).sum())
        if union == 0: continue
        iou = inter / union
        if iou >= 0.8:
            def verdict(e):
                r = verification.get(f"{cls}/{e}")
                return f"{r['status']}" + (f"->{r.get('target') or r.get('also_duplicates')}" if r and (r.get('target') or r.get('also_duplicates')) else "") if r else "-"
            rows.append(dict(class_name=cls, image_id=img, a=x, b=y, iou=round(iou, 3),
                             area_a=int(mx.sum()), area_b=int(my.sum()),
                             a_status=f"{sx}:{verdict(x)}", b_status=f"{sy}:{verdict(y)}"))
    print(img, len(masks), "masks", flush=True)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/analysis/duplicate_mask_pairs.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("pairs >= 0.8:", len(rows))
