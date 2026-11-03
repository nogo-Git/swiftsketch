"""Training data from a list of npz and a list of SVG keys, batched by stroke count.

    list file   "class file.npz" per line (outputs/teacher_v2/selection.txt or
                outputs/swiftsketch_data/lists/*.txt); the npz is <root>/<class>/<file>
    keys        e.g. svg_16s svg_24s svg_32s: one sample per (file, key); the SVG must
                have exactly n paths (n = the number in the key)

Each sample is prepared as utils/get_data.py does (sort_by, scale to the canvas,
normalize to [-1, 1] * scaling_factor, the target image rendered with diffvg); the
image features (one per file, shared by its keys) come from the npz key
<image_features_type>_features. Rendered targets are kept in float16 to hold 15,840
samples in memory (float32 for the batch).

The cache (<cache_dir>/<name>.pt) records the list file's content, the root, the keys
and the settings, and is rebuilt when any of them differ.

BucketBatchSampler: every batch holds one n (drop_last per n); the batch order is
shuffled across n, with a seed per epoch.
"""

import hashlib
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

import utils.sketch_utils as utils
from utils.get_data import normalize_control_points


def stroke_count(key):
    digits = "".join(ch for ch in key if ch.isdigit())
    if not digits:
        raise ValueError(f"no stroke count in key {key}")
    return int(digits)


class NStrokeDataset(Dataset):
    def __init__(self, points, images, features, feature_index, n):
        self.points, self.images, self.features = points, images, features
        self.feature_index, self.n = feature_index, n

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        return self.points[i], self.images[i].float(), self.features[self.feature_index[i]]


class BucketBatchSampler(Sampler):
    def __init__(self, n_of_sample, batch_size, seed):
        self.groups = {}
        for i, n in enumerate(n_of_sample):
            self.groups.setdefault(n, []).append(i)
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(f"{self.seed}-{self.epoch}")
        batches = []
        for n in sorted(self.groups):
            idx = self.groups[n][:]
            rng.shuffle(idx)
            batches += [idx[k:k + self.batch_size] for k in range(0, len(idx) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum(len(v) // self.batch_size for v in self.groups.values())


def create_data_set(list_file, root, keys, image_features_type, canvas_width, canvas_height, device,
                    scaling_factor, sort_by, cache_dir, name):
    list_text = Path(list_file).read_text()
    meta = {"list_sha256": hashlib.sha256(list_text.encode()).hexdigest(), "root": str(Path(root).resolve()),
            "keys": list(keys), "image_features_type": image_features_type, "canvas": [canvas_width, canvas_height],
            "scaling_factor": scaling_factor, "sort_by": sort_by}
    cache_path = Path(cache_dir) / f"{name}.pt"
    if cache_path.exists():
        cache = torch.load(cache_path)
        if cache["meta"] == meta:
            print(f"load data from cache {cache_path}", flush=True)
            return NStrokeDataset(cache["points"], cache["images"], cache["features"], cache["feature_index"],
                                  cache["n"])
        print(f"cache {cache_path} was built for other data; rebuilding", flush=True)

    features_key = f"{image_features_type}_features"
    points, images, features, feature_index, ns = [], [], [], [], []
    rows = [line.split() for line in list_text.splitlines() if line.strip()]
    for i, (cls, fname) in enumerate(rows):
        path = Path(root) / cls / fname
        entry = utils.load_entry(str(path), list(keys), features_key)
        if features_key not in entry:
            raise SystemExit(f"{path}: no {features_key} (tools/swiftsketch_features.py)")
        features.append(entry[features_key].to("cpu"))
        for key in keys:
            n = stroke_count(key)
            svg = entry[key]
            control_points, size = utils.extract_control_points_from_svg(svg)
            if control_points.shape[0] != n:
                raise SystemExit(f"{path} {key}: {control_points.shape[0]} paths, expected {n}")
            control_points = control_points.to(device)
            if sort_by != "no_sorting":
                mask = entry["mask"] if sort_by in ("contour", "contour_and_attn") else None
                attn = entry["attn_map"] if sort_by == "contour_and_attn" else None
                control_points = utils.sort_strokes(control_points, sort_by, svg, mask, attn)
            control_points = control_points * (canvas_width / size)
            points.append(normalize_control_points(control_points, canvas_width, scaling_factor).to("cpu"))
            rendered, _ = utils.rander_image_from_points(control_points.unsqueeze(0), canvas_width, canvas_height)
            images.append(rendered[0].to("cpu").half())
            feature_index.append(len(features) - 1)
            ns.append(n)
        if i % 500 == 0:
            print(f"data {i + 1}/{len(rows)}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save({"meta": meta, "points": points, "images": images, "features": features,
                "feature_index": feature_index, "n": ns}, tmp)
    os.replace(tmp, cache_path)
    print(f"data: {len(rows)} files, {len(points)} samples, n = {sorted(set(ns))}; cache {cache_path}", flush=True)
    return NStrokeDataset(points, images, features, feature_index, ns)


def describe(dataset):
    counts = {}
    for n in dataset.n:
        counts[n] = counts.get(n, 0) + 1
    return json.dumps(counts, sort_keys=True)
