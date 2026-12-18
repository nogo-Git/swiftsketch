"""Zoom the eyes of the input image, generate, warp the sketch back (no training, CPU; the user's request of 12/18
after the seminar: "first see whether the spatial resolution matters").

Warp: a smooth radial zoom about each eye centre (the centroids of the components of the SAM 3 eye mask of the
evaluation, as tools/eye_size.py: an upper bound that looks at the answer). For a centre c, radius R and factor s,
a point at distance r < R goes to distance g(r) = r (1 + (s - 1) (1 - r / R)^2): g(0) = 0, g'(0) = s, g(R) = R,
g'(R) = 1 (C1 with the identity outside R), monotone for s <= 3 (g' >= 1 - (s - 1) / 3). Two eyes: the zooms are
applied one after the other (the second centre moved by the first). R = 3 x the longer side of the eye
component's bounding box (512 px frame), clipped to [24, 128].
Control: the same zooms (same number, R and s) about points drawn at random (seed: crc32 of the sample) inside the
object and outside every element mask, farther than R from the eye mask when possible.

Conditions: x1 (the warp's code with s = 1; must reproduce the existing generation), eye2, eye3, ctl2, ctl3.
Image features: the stored features of the npz (computed on a GPU in fp16) plus the difference that the warp makes
to the features computed here on the CPU (CLIP RN101 layer 3 of the masked image, as tools/swiftsketch_features.py):
    feat = stored + (cpu(warped masked image) - cpu(masked image))
so that x1 gives the stored features exactly (the CPU features differ from the stored ones by up to ~0.5).
Generation: (iii) 500's diffusion, as train_refine_stages.gen (seed 0: fixseed(n) per n, the list order, batches of
24, 50 steps, guidance 2.5, no clipping). The strokes' control points are moved back with the inverse warp (on the
512 frame). Then "raw" (as they are) and "F1" (F1's refinement with the original image's stored features).
"warped" keeps the sketch before the inverse warp (for the figures only).
Resume: per batch of 24 images (the noise of the skipped batches is drawn again so that the draws stay the same).

    prep        OUT/warps/<class>/<stem>.json (centres, R), OUT/feats/<cond>/<class>/<stem>.npy,
                OUT/warped/<cond>/<class>/<stem>.png (the warped masked input)
    gen [N..]   OUT/sketches/<cond>/<kind>/<class>/<stem>/n<N>.svg, .png, _w5.png
    roundtrip   the teacher V2 through the warp: per stroke, the warped curve (64 points) fit by a cubic in least
                squares (same t), its control points moved back -> OUT/roundtrip/<cond>/... (512, width 5.0) and the
                original teacher rendered the same way
    score       OUT/scores.csv, OUT/roundtrip_scores.csv
    report      OUT/table.csv, OUT/report.md
    figs        OUT/figs/*.png
OUT = outputs/swiftsketch_eval/eye_zoom. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10. Never on npalgpu01/06.
"""

import csv
import json
import os
import re
import subprocess
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_refine_stages as trs  # noqa: E402

OUT = trs.EV / "eye_zoom"
CONDS = {"x1": ("eye", 1.0), "eye2": ("eye", 2.0), "eye3": ("eye", 3.0), "ctl2": ("ctl", 2.0), "ctl3": ("ctl", 3.0)}
KINDS = ("raw", "F1")
NS = (16, 24, 32)
BATCH = 24
GUIDANCE = 2.5
R_FACTOR, R_MIN, R_MAX = 3.0, 24.0, 128.0
CANVAS, INPUT = 512, 224
FEATURES_KEY = "CLIPMiddle_layer4_features"
BANNED_HOSTS = ("npalgpu01", "npalgpu06")


# ---------------------------------------------------------------- the warp (no file access; tested)

def g(r, R, s):
    u = np.clip(r / R, 0, 1)
    return np.where(r < R, r * (1 + (s - 1) * (1 - u) ** 2), r)


def g_inv(rp, R, s):
    """the r with g(r) = rp (Newton from rp / s; exact identity for s = 1)"""
    rp = np.asarray(rp, dtype=np.float64)
    if s == 1:
        return rp.copy()
    r = np.where(rp < R, rp / s, rp)
    for _ in range(30):
        u = r / R
        f = r * (1 + (s - 1) * (1 - u) ** 2) - rp
        d = 1 + (s - 1) * (1 - u) * (1 - 3 * u)
        r = np.where(rp < R, np.clip(r - f / d, 0, R), rp)
    return r


def zoom(points, c, R, s, inverse=False):
    """points (..., 2) x, y moved by one radial zoom (or its inverse)"""
    p = np.asarray(points, dtype=np.float64)
    d = p - np.asarray(c, dtype=np.float64)
    r = np.hypot(d[..., 0], d[..., 1])
    if s == 1:
        return p.copy()
    r2 = g_inv(r, R, s) if inverse else g(r, R, s)
    f = np.where(r > 0, r2 / np.where(r > 0, r, 1), 1.0)
    return np.asarray(c) + d * f[..., None]


class Warp:
    """zooms applied in order; centres given in the original frame (each moved by the zooms before it)"""

    def __init__(self, centres, radii, s):
        self.s = float(s)
        self.zooms = []
        for c, R in zip(centres, radii):
            c2 = self.forward(np.asarray(c, dtype=np.float64))
            self.zooms.append((c2, float(R)))

    def forward(self, p):
        for c, R in self.zooms:
            p = zoom(p, c, R, self.s)
        return p

    def inverse(self, p):
        for c, R in reversed(self.zooms):
            p = zoom(p, c, R, self.s, inverse=True)
        return p


def warp_image(arr, warp, order=1, fill=255):
    """W(y) = I(warp^-1(y)) of an (H, W[, C]) array on the 512 frame (pixel centres at +0.5)"""
    from scipy.ndimage import map_coordinates

    h, w = arr.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    src = warp.inverse(np.stack([xs + 0.5, ys + 0.5], -1)) - 0.5
    if np.array_equal(src, np.stack([xs, ys], -1)):
        return arr.copy()
    chans = [arr] if arr.ndim == 2 else [arr[..., i] for i in range(arr.shape[2])]
    out = [map_coordinates(ch.astype(np.float64), [src[..., 1], src[..., 0]], order=order, mode="constant", cval=fill)
           for ch in chans]
    out = out[0] if arr.ndim == 2 else np.stack(out, -1)
    return np.clip(np.rint(out), 0, 255).astype(arr.dtype) if arr.dtype == np.uint8 else out.astype(arr.dtype)


def bernstein(t):
    t = np.asarray(t)[:, None]
    return np.hstack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3])


def fit_cubic(points, t):
    """least squares cubic control points (4, 2) of points (m, 2) at parameters t"""
    return np.linalg.lstsq(bernstein(t), points, rcond=None)[0]


def roundtrip_segment(ctrl, warp, m=64):
    """the control points (4, 2) after: warp the curve, fit a cubic, move the fitted control points back"""
    t = np.linspace(0, 1, m)
    curve = bernstein(t) @ ctrl
    return warp.inverse(fit_cubic(warp.forward(curve), t))


# ---------------------------------------------------------------- centres

def components(mask, rel=0.1, min_px=10):
    from scipy.ndimage import find_objects, label

    lab, k = label(mask, structure=np.ones((3, 3), dtype=int))
    if not k:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    keep = [i for i in range(k) if sizes[i] >= max(min_px, rel * sizes.max())]
    out = []
    for i in keep:
        ys, xs = np.nonzero(lab == i + 1)
        sl = find_objects(lab)[i]
        long_side = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        out.append({"centre": [float(xs.mean() + 0.5), float(ys.mean() + 0.5)], "area": int(sizes[i]),
                    "radius": float(np.clip(R_FACTOR * long_side, R_MIN, R_MAX))})
    return sorted(out, key=lambda e: e["centre"][0])


def control_centres(obj, elements, eye, radii, seed):
    """random points in the object, outside every element mask, farther than R from the eye mask when possible"""
    from scipy.ndimage import distance_transform_edt

    rng = np.random.default_rng(seed)
    free = obj & ~elements
    deye = distance_transform_edt(~eye)
    out = []
    for R in radii:
        for need in (R, R / 2, 0):
            ys, xs = np.nonzero(free & (deye > need))
            if len(ys):
                break
        if not len(ys):
            ys, xs = np.nonzero(obj)
        i = rng.integers(len(ys))
        out.append({"centre": [float(xs[i] + 0.5), float(ys[i] + 0.5)], "radius": float(R), "eye_dist": float(deye[ys[i], xs[i]])})
    return out


# ---------------------------------------------------------------- prep

def host_ok():
    if os.uname().nodename.split(".")[0] in BANNED_HOSTS:
        raise SystemExit(f"not on {os.uname().nodename} (npalgpu01 / 06 are to be stopped; the user's instruction)")


def warp_of(info, cond):
    kind, s = CONDS[cond]
    e = info["eye"] if kind == "eye" else info["ctl"]
    return Warp([x["centre"] for x in e], [x["radius"] for x in e], s)


def prep():
    import torch

    import eye_size
    import tolerance_strokes as ts

    host_ok()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    sys.path.insert(0, str(trs.SS))
    cwd = os.getcwd()
    os.chdir(trs.SS)
    import model.image_features_models as models
    import utils.sketch_utils as su
    from PIL import Image

    net = models.CLIPMidlleFeutures(torch.device("cpu"), 3)
    os.chdir(cwd)
    masks_of = ts.SetMasks("heldout")
    for c, f in trs.items("heldout"):
        stem = Path(f).stem
        wpath = OUT / "warps" / c / f"{stem}.json"
        done = wpath.exists() and all((OUT / "feats" / k / c / f"{stem}.npy").exists() for k in CONDS)
        if done:
            continue
        entry = su.load_entry(str(trs.data_root("heldout") / c / f))
        masked = np.asarray(su.create_masked_image(entry["image"], entry["mask"]))
        _, eye = eye_size.eye_mask("heldout", c, stem)
        ref = masks_of(c, stem)
        obj = np.asarray(entry["mask"]) > 0
        elements = np.zeros_like(obj)
        for m in ref["full"].values():
            elements |= m
        if eye is None or not eye.any():
            info = {"eye": [], "ctl": []}
        else:
            ec = components(eye)
            info = {"eye": ec, "ctl": control_centres(obj, elements, eye, [e["radius"] for e in ec],
                                                       zlib.crc32(stem.encode()))}
        with torch.no_grad():
            base = net(Image.fromarray(masked)).numpy()
        stored = np.asarray(entry[FEATURES_KEY], dtype=np.float32)
        info["iou"] = {}
        for cond in CONDS:
            w = warp_of(info, cond)
            img = warp_image(masked, w)
            if cond == "x1" and not np.array_equal(img, masked):
                raise SystemExit(f"{stem}: x1 changed the image")
            with torch.no_grad():
                feat = net(Image.fromarray(img)).numpy()
            out = stored + (feat - base)
            if cond == "x1" and not np.array_equal(out, stored):
                raise SystemExit(f"{stem}: x1 changed the features")
            p = OUT / "feats" / cond / c / f"{stem}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, out.astype(np.float32))
            q = OUT / "warped" / cond / c / f"{stem}.png"
            q.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(q)
            wo = warp_image(obj.astype(np.uint8) * 255, w, order=0, fill=0) > 127
            info["iou"][cond] = float((wo & obj).sum() / (wo | obj).sum())
            info.setdefault("feat_delta", {})[cond] = float(np.abs(feat - base).mean())
        info["cpu_vs_stored_max"] = float(np.abs(base - stored).max())
        wpath.parent.mkdir(parents=True, exist_ok=True)
        wpath.write_text(json.dumps(info))
        print("prep", c, stem, len(info["eye"]), {k: round(v, 3) for k, v in info["iou"].items()}, flush=True)
    return 0


# ---------------------------------------------------------------- gen

def to_pixels(points, args):
    import utils.sketch_utils as su

    return su.denormalize_points(points, args.scaling_factor, args.canvas_width)


def to_norm(pixels, args):
    return (pixels / args.canvas_width * 2 - 1) * args.scaling_factor


def gen(ns=NS):
    import torch

    host_ok()
    sys.path.insert(0, str(trs.SS))
    os.chdir(trs.SS)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    from utils import dist_util

    dist_util.setup_dist(0)
    import diffusion.Loss_computation as loss_computation

    class NoLPIPS:
        def __init__(self, args):
            pass

    loss_computation.LPIPS = NoLPIPS
    import utils.sketch_utils as su
    from ncond.generate_n import Sampler, load, write_sketch
    from swiftsketch_final_eval import redraw
    from utils.fixseed import fixseed

    spec = json.loads(trs.DIFFUSIONS["iii500"].read_text())
    f1 = json.loads(trs.EXTRA_SPEC["F1"].read_text())
    assert Path(f1["diffusion"]) == Path(spec["diffusion"])
    sampler = Sampler(spec["diffusion"], spec["refine"], GUIDANCE)
    refine = load(str(trs.EXTRA_REFINE["iii500"][1]))[1]
    cfg, diff, args = sampler.model, sampler.diffusion, sampler.args
    rows = trs.items("heldout")
    stems = [(c, Path(f).stem) for c, f in rows]
    stored = [su.load_entry(str(trs.data_root("heldout") / c / f))[FEATURES_KEY] for c, f in rows]
    infos = [json.loads((OUT / "warps" / c / f"{s}.json").read_text()) for c, s in stems]
    for cond in CONDS:
        feats_all = [torch.from_numpy(np.load(OUT / "feats" / cond / c / f"{s}.npy")) for c, s in stems]
        warps = [warp_of(info, cond) for info in infos]
        for n in ns:
            paths = {k: [OUT / "sketches" / cond / k / c / s / f"n{n}.svg" for c, s in stems] for k in (*KINDS, "warped")}
            fixseed(trs.SEED * 1000 + n)
            for k in range(0, len(rows), BATCH):
                bs = len(rows[k:k + BATCH])
                if all(p.with_name(f"n{n}_w5.png").exists() for ps in paths.values() for p in ps[k:k + BATCH]):
                    torch.randn(bs, n, 4, 2)  # the same draws as a generation of this batch
                    for _ in range(diff.num_timesteps):
                        torch.randn(bs, n, 4, 2)
                    continue
                feats = torch.stack(feats_all[k:k + BATCH])
                with torch.no_grad():
                    img = torch.randn(bs, n, 4, 2)
                    for t in range(diff.num_timesteps - 1, -1, -1):
                        tt = torch.full((bs,), t, dtype=torch.long)
                        img = diff.p_sample(cfg, img, tt, clip_denoised=False, image_features=feats,
                                            scale=torch.full((bs,), GUIDANCE))["sample"]
                    pix = to_pixels(img, args).double().numpy() * (CANVAS / INPUT)
                    back = np.stack([w.inverse(p.reshape(-1, 2)).reshape(p.shape)
                                     for w, p in zip(warps[k:k + BATCH], pix)]) * (INPUT / CANVAS)
                    back_norm = to_norm(torch.from_numpy(back).float(), args)
                    if cond == "x1":
                        back_norm = img  # s = 1: the inverse is the identity; keep the exact tensor
                        assert np.allclose(back, to_pixels(img, args).double().numpy(), atol=1e-4)
                    t0 = torch.zeros(bs, dtype=torch.long)
                    feats0 = torch.stack([torch.as_tensor(x) for x in stored[k:k + BATCH]])
                    pts = {"warped": img, "raw": back_norm, "F1": refine(x=back_norm, timesteps=t0, image_features=feats0)}
                for kind, p in pts.items():
                    for q, path in zip(p, paths[kind][k:k + BATCH]):
                        write_sketch(q, args, path)
                for kind in paths:
                    redraw(OUT / "sketches" / cond / kind, rows[k:k + BATCH], f"n{n}")
                print(f"gen {cond} n={n} images {k}..{k + bs - 1}", flush=True)
    return 0


# ---------------------------------------------------------------- roundtrip of the teacher

def parse_d(d):
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", d)]
    return np.array(nums).reshape(-1, 2)


def roundtrip():
    import cairosvg

    host_ok()
    for c, f in trs.items("heldout"):
        stem = Path(f).stem
        info = json.loads((OUT / "warps" / c / f"{stem}.json").read_text())
        for n in NS:
            src = trs.gen_dir("heldout", "teacher_V2") / c / stem / f"n{n}_s{trs.SEED}.svg"
            text = src.read_text()
            for cond in ("orig", *[k for k in CONDS if k != "x1"]):
                png = OUT / "roundtrip" / cond / c / stem / f"n{n}_w5.png"
                if png.exists():
                    continue
                out = text
                if cond != "orig":
                    w = warp_of(info, cond)

                    def sub(m):
                        pts = parse_d(m.group(2))
                        if (len(pts) - 1) % 3:
                            raise SystemExit(f"{src}: not cubic")
                        new = []
                        for i in range(0, len(pts) - 1, 3):
                            seg = roundtrip_segment(pts[i:i + 4], w)
                            new += list(seg) if not new else list(seg[1:])
                        new = np.array(new)
                        d = f"M {new[0][0]} {new[0][1]}" + "".join(
                            f" C {a[0]} {a[1]} {b[0]} {b[1]} {e[0]} {e[1]}" for a, b, e in
                            zip(new[1::3], new[2::3], new[3::3]))
                        return m.group(1) + d + '"'

                    out = re.sub(r'(<path[^>]*\sd=")([^"]+)"', sub, text)
                png.parent.mkdir(parents=True, exist_ok=True)
                png.with_name(f"n{n}.svg").write_text(out)
                png.write_bytes(cairosvg.svg2png(bytestring=out.encode(), output_width=512, output_height=512,
                                                 background_color="white"))
    return 0


# ---------------------------------------------------------------- score

def measure_job(job):
    import data_scale as ds
    import tolerance_strokes as ts

    key, (name, c, s, n, png, svg) = job
    row = ds.measure_job((name, c, s, n, png, svg))
    row["R_out"], _ = trs.recall(ts.reference("heldout"), c, s, Path(png))
    return {"cond": key[0], "kind": key[1], **row}


def f4(d, n):
    sdir = d / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    tag = f"n{n}_w5"
    prf = sdir / f"{tag}_edge_prf.csv"
    if not prf.exists():
        with (sdir / f"{tag}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["reference_image", "sketch_image", "class_name", "stroke_count", "sample_id"])
            for c, f in trs.items("heldout"):
                s = Path(f).stem
                w.writerow([trs.refs_dir("heldout") / c / f"{s}.png", d / c / s / f"{tag}.png", c, n, s])
        subprocess.run([trs.PY, str(trs.REPO / "tools/measure_edge_prf.py"), "--inputs", str(sdir), "--conditions", tag,
                        "--teed", str(trs.refs_dir("heldout") / "teed"), "--output", str(prf)], check=True,
                       cwd=trs.REPO, stdout=subprocess.DEVNULL)
    return {r["sample_id"]: float(r["f_score"]) for r in csv.DictReader(prf.open()) if float(r["sigma"]) == 4.0}


def score(workers=8):
    import data_scale as ds

    host_ok()
    os.chdir(trs.REPO)
    keys = [(cond, kind, OUT / "sketches" / cond / kind) for cond in CONDS for kind in KINDS]
    keys += [("existing", k, trs.gen_dir("heldout", m)) for k, m in (("raw", "raw_iii500"), ("F1", "F1"))]
    jobs, rt_jobs = [], []
    for cond, kind, d in keys:
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                tag = f"n{n}" if cond != "existing" else f"n{n}_s{trs.SEED}"
                jobs.append(((cond, kind), ("opt120", c, s, n, str(d / c / s / f"{tag}_w5.png"), str(d / c / s / f"{tag}.svg"))))
    for cond in ("orig", *[k for k in CONDS if k != "x1"]):
        d = OUT / "roundtrip" / cond
        for c, f in trs.items("heldout"):
            s = Path(f).stem
            for n in NS:
                rt_jobs.append(((cond, "teacher"), ("opt120", c, s, n, str(d / c / s / f"n{n}_w5.png"), str(d / c / s / f"n{n}.svg"))))
    with Pool(workers) as pool:
        rows = list(pool.imap(measure_job, jobs, chunksize=8))
        rt = list(pool.imap(measure_job, rt_jobs, chunksize=8))
    f4s = {}
    for r in rows:
        key = (r["cond"], r["kind"], int(r["n"]))
        if key not in f4s:
            dd = next(x[2] for x in keys if x[0] == r["cond"] and x[1] == r["kind"])
            f4s[key] = f4(dd, r["n"]) if r["cond"] != "existing" else existing_f4(r["kind"], r["n"])
        r["F4"] = f4s[key].get(r["sample"], "")
    ds.write_rows(OUT / "scores.csv", rows)
    for r in rt:
        key = (r["cond"], "teacher", int(r["n"]))
        if key not in f4s:
            f4s[key] = f4(OUT / "roundtrip" / r["cond"], r["n"])
        r["F4"] = f4s[key].get(r["sample"], "")
    ds.write_rows(OUT / "roundtrip_scores.csv", rt)
    print(f"{len(rows)} + {len(rt)} rows", flush=True)
    return 0


def existing_f4(kind, n):
    method = {"raw": "raw_iii500", "F1": "F1"}[kind]
    out = {}
    for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
        if r["set"] == "heldout" and r["method"] == method:
            out[r["sample"]] = float(r["F4"])
    return out


# ---------------------------------------------------------------- report

def teacher_rows():
    import data_scale as ds

    t = {(r["set"], r["sample"], int(r["n"])): dict(r) for r in csv.DictReader((ds.OUT / "scores/teacher.csv").open())}
    for n in NS:
        for r in csv.DictReader((trs.OUT / f"per_image_n{n}.csv").open(newline="")):
            if r["set"] == "heldout" and r["method"] == "teacher_V2":
                t[("opt120", r["sample"], n)]["R_out"] = r["R_out"]
                t[("opt120", r["sample"], n)]["F4"] = r["F4"]
    return t


def summary_of(sel, teacher):
    import data_scale as ds

    out = ds.summarize_rows(sel, teacher, {r["sample"] for r in sel})
    pairs = [(float(r["R_out"]), float(teacher[("opt120", r["sample"], int(r["n"]))]["R_out"])) for r in sel]
    out["R_out"] = float(np.mean([a for a, _ in pairs]) / np.mean([b for _, b in pairs]))
    f = [float(r["F4"]) for r in sel if r["F4"] != ""]
    out["F4"] = float(np.mean(f)) if f else float("nan")
    out["images"] = len({r["sample"] for r in sel})
    return out


def report():
    import data_scale as ds

    rows = list(csv.DictReader((OUT / "scores.csv").open(newline="")))
    rt = list(csv.DictReader((OUT / "roundtrip_scores.csv").open(newline="")))
    infos = {Path(p).stem: json.loads(Path(p).read_text()) for p in (OUT / "warps").glob("*/*.json")}
    with_eyes = {s for s, i in infos.items() if i["eye"]}
    teacher = teacher_rows()
    table = []
    for cond in ("existing", *CONDS):
        for kind in KINDS:
            for n in (*NS, "all"):
                sel = [r for r in rows if r["cond"] == cond and r["kind"] == kind and r["sample"] in with_eyes
                       and (n == "all" or int(r["n"]) == n)]
                table.append({"cond": cond, "kind": kind, "n": n, **summary_of(sel, teacher)})
    ds.write_rows(OUT / "table.csv", table)
    # x1 against the existing generation
    old = {(r["kind"], r["sample"], r["n"]): r for r in rows if r["cond"] == "existing"}
    chk = {}
    for kind in KINDS:
        d = [abs(float(r["R_elem_4"]) - float(old[(kind, r["sample"], r["n"])]["R_elem_4"])) for r in rows
             if r["cond"] == "x1" and r["kind"] == kind and not np.isnan(float(r["R_elem_4"]))]
        chk[kind] = (max(d), sum(x < 1e-9 for x in d), len(d))
    svg_same = 0
    svg_all = 0
    for c, f in trs.items("heldout"):
        s = Path(f).stem
        for n in NS:
            a = (OUT / "sketches/x1/raw" / c / s / f"n{n}.svg").read_text()
            b = (trs.gen_dir("heldout", "raw_iii500") / c / s / f"n{n}_s{trs.SEED}.svg").read_text()
            svg_same += a == b
            svg_all += 1
    # roundtrip of the teacher
    rtt = {}
    for cond in ("orig", *[k for k in CONDS if k != "x1"]):
        sel = [r for r in rt if r["cond"] == cond and r["sample"] in with_eyes]
        rtt[cond] = {m: float(np.nanmean([float(r[m]) for r in sel])) for m in ("R_elem_4", "R_out", "eyes")}
    ious = {k: [i["iou"][k] for s, i in infos.items() if s in with_eyes] for k in CONDS}
    names = {"existing": "既存", "x1": "×1", "eye2": "目 ×2", "eye3": "目 ×3", "ctl2": "対照 ×2", "ctl3": "対照 ×3"}
    md = ["# 入力の目を拡大して生成し、スケッチを逆変換する（学習なし）", "",
          f"tools/eye_zoom.py。(iii) 500 の拡散（50 ステップ、guidance 2.5、乱数 0）、opt120 の目がある {len(with_eyes)} 枚、"
          "CPU（npalgpu05）。目の位置は評価の SAM 3 のマスク（答えを見た上限）。保持率・本数比は教師 V2 に対する値、F4 は平均。", "",
          "## 確認", "",
          f"- ×1 と既存の生成：精製の前の SVG が {svg_same} / {svg_all} で同一。R_elem の差の最大は精製の前 {chk['raw'][0]:.1e}"
          f"（{chk['raw'][1]} / {chk['raw'][2]} が一致）、F1 {chk['F1'][0]:.1e}（{chk['F1'][1]} / {chk['F1'][2]}）",
          "- 逆変換の精度（教師 V2 の線を変形 → 3 次曲線で当てはめ → 制御点を逆変換、目がある画像・n 3 つの平均）："
          "R_elem・R_out・eyes は、元 " + "・".join(f"{rtt['orig'][m]:.3f}" for m in ("R_elem_4", "R_out", "eyes")) + "、" +
          "、".join(f"{names[k]} " + "・".join(f"{rtt[k][m] - rtt['orig'][m]:+.3f}" for m in ("R_elem_4", "R_out", "eyes"))
                   for k in ("eye2", "eye3", "ctl2", "ctl3")) + "（元との差）",
          "- 前景マスクの変形前後の IoU（中央値）：" + "、".join(f"{names[k]} {np.median(v):.3f}" for k, v in ious.items() if k != "x1"), ""]
    for kind, title in (("raw", "精製の前"), ("F1", "F1 の精製の後（元の画像の特徴で）")):
        md += [f"## {title}（n = 16・24・32 をまとめた値）", "",
               "| 条件 | 目の本数比 | 目 ≥ 1 | eyes | R_elem | R_out | F4 |", "|---|---|---|---|---|---|---|"]
        for cond in ("x1", "eye2", "eye3", "ctl2", "ctl3"):
            e = next(x for x in table if x["cond"] == cond and x["kind"] == kind and x["n"] == "all")
            md.append(f"| {names[cond]} | {e['k_eyes']:.2f} | {e['eye1_student']:.2f} | {e['eyes']:.2f} | "
                      f"{e['R_elem_4']:.2f} | {e['R_out']:.2f} | {e['F4']:.3f} |")
        e = next(x for x in table if x["cond"] == "x1" and x["kind"] == kind and x["n"] == "all")
        md += ["", f"教師の目 ≥ 1 は {e['eye1_teacher']:.2f}。", ""]
    md += ["## n ごとの目の本数比（精製の前 / F1）", "", "| 条件 | n = 16 | n = 24 | n = 32 |", "|---|---|---|---|"]
    for cond in ("x1", "eye2", "eye3", "ctl2", "ctl3"):
        cells = []
        for n in NS:
            a = next(x for x in table if x["cond"] == cond and x["kind"] == "raw" and x["n"] == n)
            b = next(x for x in table if x["cond"] == cond and x["kind"] == "F1" and x["n"] == n)
            cells.append(f"{a['k_eyes']:.2f} / {b['k_eyes']:.2f}")
        md.append(f"| {names[cond]} | " + " | ".join(cells) + " |")
    md.append("")
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    print(OUT / "report_tables.md")
    return 0


# ---------------------------------------------------------------- figures

def figs(samples=("cat_311", "dog_888", "fish_1442", "bird_1329"), n=32):
    from PIL import Image, ImageDraw

    out = OUT / "figs"
    out.mkdir(parents=True, exist_ok=True)
    rows = {Path(f).stem: c for c, f in trs.items("heldout")}
    cols = [("warped", "x1", None), ("warped", "eye2", None), ("warped", "ctl2", None),
            ("sk", "x1", "raw"), ("sk", "eye2", "warped"), ("sk", "eye2", "raw"), ("sk", "ctl2", "raw"),
            ("sk", "x1", "F1"), ("sk", "eye2", "F1")]
    labels = ["input x1", "input eye x2", "input ctl x2", "x1 raw", "eye x2 (warped frame)", "eye x2 raw (back)",
              "ctl x2 raw (back)", "x1 F1", "eye x2 F1"]
    size = 256
    picks = [s for s in samples if s in rows] or list(rows)[:4]
    sheet = Image.new("RGB", (size * len(cols), (size + 18) * len(picks) + 18), "white")
    dr = ImageDraw.Draw(sheet)
    for j, lab in enumerate(labels):
        dr.text((j * size + 4, 2), lab, fill="black")
    for i, s in enumerate(picks):
        c = rows[s]
        for j, (what, cond, kind) in enumerate(cols):
            p = (OUT / "warped" / cond / c / f"{s}.png") if what == "warped" else \
                (OUT / "sketches" / cond / kind / c / s / f"n{n}_w5.png")
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB").resize((size, size)), (j * size, 18 + i * (size + 18)))
        dr.text((4, 18 + i * (size + 18) + size), f"{s} n={n}", fill="black")
    sheet.save(out / f"examples_n{n}.png")
    print(out / f"examples_n{n}.png")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        sys.exit(gen(tuple(int(x) for x in sys.argv[2:]) or NS))
    sys.exit({"prep": prep, "roundtrip": roundtrip, "score": score, "report": report, "figs": figs}[cmd]())
