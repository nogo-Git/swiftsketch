"""Targets of the contour losses of ncond/train_n_dice.py (CPU only).

Per image of the list (512 x 512, the frame of the teacher SVG and of the npz mask):
    C    the element contours of R_elem (the SAM 3 masks of the V2 table, boundary minus the pixels within
         4 px of the object outline, elements with fewer than 30 contour pixels left out): the union
         outputs/points_weight/contours_<CONTOURS>.npz of tools/points_weight.py (built with the code of the
         evaluation's R_elem); checked here again for a sample of images by tools/points_weight.element_contours
    O    the object outline: the boundary of the npz mask (mask > 0 minus its 3 x 3 erosion), as R_out
    U5   O | C drawn as a line of the sketches' width: the pixels within WIDTH / 2 px of O | C (the T of D2
         is U5 put through the same blur and the same squashing as the sketch, in the training)

    build LIST NAME   -> OUT/targets_NAME.npz (keys class__file.npz -> packed bits of C and of U5, 2 x 512 x 512)
                         and OUT/targets_NAME.csv (C px, O px, U5 px per image), OUT/targets_NAME.json (summary:
                         images, the images with an empty C, the recheck of C)

OUT = outputs/dice_loss.
Usage: python tools/dice_targets.py build outputs/swiftsketch_data/lists/v2_3000_final.txt v2_3000_final
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import points_weight as pw  # noqa: E402

OUT = REPO / "outputs/dice_loss"
SIZE = 512
WIDTH = 5.0  # the sketch's line in the 512 frame (the evaluation's w5)
CONTOURS = "v2_3000_final"
RECHECK = 60  # images whose C is computed again from the SAM 3 masks


def outline_of(mask):
    fg = np.asarray(mask) > 0
    return fg & ~binary_erosion(fg, np.ones((3, 3), dtype=bool))


def thick(union, width=WIDTH):
    return distance_transform_edt(~union) <= width / 2 if union.any() else np.zeros_like(union)


def load(name):
    """{"class/file": (C, U5)} bool 512 x 512"""
    z = np.load(OUT / f"targets_{name}.npz")
    out = {}
    for k in z.files:
        bits = np.unpackbits(z[k])[:2 * SIZE * SIZE].reshape(2, SIZE, SIZE).astype(bool)
        out[k.replace("__", "/")] = (bits[0], bits[1])
    return out


def _one(item):
    (cls, f), c, recheck = item
    with np.load(pw.V2_FINAL / cls / f, allow_pickle=True) as d:
        mask = np.asarray(d["mask"])
    if mask.shape != (SIZE, SIZE):
        raise SystemExit(f"{cls}/{f}: mask {mask.shape}")
    o = outline_of(mask)
    u5 = thick(o | c)
    same = None
    if recheck:
        contours, _ = pw.element_contours(cls, Path(f).stem, mask.astype(np.float32))
        again = np.zeros((SIZE, SIZE), dtype=bool)
        for x in contours.values():
            again |= x
        same = bool((again == c).all())
    return cls, f, np.packbits(np.stack([c, u5])), int(c.sum()), int(o.sum()), int(u5.sum()), same


def build(list_path, name):
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    rows = pw.rows_of(list_path)
    contours = pw.load_contours(CONTOURS)
    missing = [f"{c}/{f}" for c, f in rows if f"{c}/{f}" not in contours]
    if missing:
        raise SystemExit(f"{len(missing)} images without contours in {CONTOURS}, e.g. {missing[:3]}")
    step = max(1, len(rows) // RECHECK)
    items = [((c, f), contours[f"{c}/{f}"], i % step == 0) for i, (c, f) in enumerate(rows)]
    arrays, table, rechecked = {}, [], []
    with ProcessPoolExecutor(16) as ex:
        for i, (c, f, packed, cpx, opx, upx, same) in enumerate(ex.map(_one, items, chunksize=8)):
            arrays[f"{c}__{f}"] = packed
            table.append({"class": c, "file": f, "C_px": cpx, "O_px": opx, "U5_px": upx})
            if same is not None:
                rechecked.append((f"{c}/{f}", same))
            if i % 500 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    bad = [k for k, s in rechecked if not s]
    if bad:
        raise SystemExit(f"C differs from the R_elem contours recomputed: {bad[:5]}")
    np.savez_compressed(OUT / f"targets_{name}.npz", **arrays)
    with (OUT / f"targets_{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    empty = [f"{r['class']}/{r['file']}" for r in table if r["C_px"] == 0]
    summary = {"list": str(list_path), "images": len(table), "empty_C": len(empty), "empty_C_files": empty,
               "C_px_mean": float(np.mean([r["C_px"] for r in table])),
               "O_px_mean": float(np.mean([r["O_px"] for r in table])),
               "U5_px_mean": float(np.mean([r["U5_px"] for r in table])), "width": WIDTH,
               "contours": f"outputs/points_weight/contours_{CONTOURS}.npz",
               "recheck": {"images": len(rechecked), "identical": sum(s for _, s in rechecked)}}
    (OUT / f"targets_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "empty_C_files"}, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        sys.exit(build(sys.argv[2], sys.argv[3]))
    raise SystemExit(__doc__)
