import csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
A = Path("outputs/analysis")
changed = set(Path(A/"duplicate_rule/changed_images.txt").read_text().split())
OLD = {16: "output_stage1/D0b", 24: "output_rerun_stage3_n/D0b", 32: "output_rerun_stage4_n32/D0b"}
def folder(p):
    rel = p.split("/ControlSketch/")[1].split("/")
    return "/".join(rel[:2])
def skel(p):
    im = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255 < 0.5
    return int(skeletonize(im).sum())
bad = []
for n in (16, 24, 32):
    tag = f"D0b_n{n}_s0"
    inputs = {r["sample_id"]: r for r in csv.DictReader(open(A/f"v2_d0b_s0_eval_inputs/{tag}.csv"))}
    scores = {r["sample_id"]: r for r in csv.DictReader(open(A/f"v2_d0b_s0_eval/{tag}_scores.csv"))}
    prf = {r["sample_id"]: int(r["n_sketch_px"]) for r in csv.DictReader(open(A/"v2_d0b_s0_edge_prf.csv"))
           if r["condition"] == tag and float(r["sigma"]) == 4.0}
    perc = {r["sample_id"]: r for r in json.load(open(A/f"perceptual_v2/{tag}_dreamsim.json"))["results"]}
    assert set(changed) <= set(inputs) and len(inputs) == len(scores) == len(prf) == len(perc) == 50
    counts = {}
    for sid, row in inputs.items():
        want = f"output_v2_d0b/{tag}" if sid in changed else OLD[n]
        src = {"eval_input(F4,Cov)": row["sketch_image"], "scores(Cov,Rec)": scores[sid]["sketch_image"],
               "perceptual(DreamSIM,MS-SSIM)": perc[sid]["xdog_image"]}
        for k, p in src.items():
            if folder(p) != want: bad.append((n, sid, k, p))
        if folder(row["reference_image"]) != folder(row["sketch_image"]): bad.append((n, sid, "reference", row["reference_image"]))
        if prf[sid] != skel(row["sketch_image"]): bad.append((n, sid, "F4 skeleton px", prf[sid]))
        counts[want] = counts.get(want, 0) + 1
        # detail JSON of coverage points at the same sketch
        d = json.load(open(scores[sid]["detail_json"]))
        if d["sketch_image"] != row["sketch_image"]: bad.append((n, sid, "detail_json", d["sketch_image"]))
    print(n, counts)
    v2 = {p.name for p in Path(f"ControlSketch/output_v2_d0b/{tag}").glob("*/*") if p.is_dir()}
    print("  v2 folder holds", len(v2), "images; == changed:", v2 == changed)
    print("  perceptual keys:", sorted(k for k in perc[next(iter(perc))] if "image" in k))
print("mismatches:", len(bad))
for b in bad: print(b)
