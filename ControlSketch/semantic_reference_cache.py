import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


# What the segmentation stage depended on before it had a key of its own. An
# entry matching these settings keeps the unkeyed file names, so caches written
# before the split stay valid.
LEGACY_SEGMENTATION = {
    "element_source": "vlm_filtered",
    "weight_source": "vlm",
    "sam3_confidence_threshold": 0.5,
    "semantic_min_area_ratio": 0.0002,
    "semantic_max_masks_per_part": 4,
    "semantic_max_part_area_ratio": 0.90,
    "union_area_check": False,
    "segmenter": "sam3",
}


def compute_segmentation_key(settings):
    """Identify one segmentation of an image, independent of the VLM call.

    The enumeration prompt does not mention the segmenter, so the VLM output is
    shared across conditions while the masks are not: two conditions differing
    only in the presence threshold must not read each other's masks.
    """
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class ReferenceCache:
    def __init__(self, root, cache_hash):
        self.root = Path(root)
        self.cache_hash = cache_hash
        self.entry_dir = self.root / cache_hash
        self.parts_path = self.entry_dir / "parts.json"
        self.masks_path = self.entry_dir / "masks.npz"
        self.segmentation_path = None
        self.segmentation_key = None
        self.legacy_segmentation = True
        self.reference_path = self.entry_dir / "reference.npz"
        self.reference_key = None

    def set_segmentation_key(self, settings):
        """Point the mask files at one segmentation condition."""
        key = compute_segmentation_key(settings)
        self.segmentation_key = key
        self.legacy_segmentation = key == compute_segmentation_key(
            LEGACY_SEGMENTATION
        )
        if self.legacy_segmentation:
            self.masks_path = self.entry_dir / "masks.npz"
            self.segmentation_path = None
        else:
            self.masks_path = self.entry_dir / f"masks_{key}.npz"
            self.segmentation_path = self.entry_dir / f"segmentation_{key}.json"
        return key

    @property
    def vlm_ready(self):
        """The enumeration is cached, so the VLM need not be loaded."""
        return self.parts_path.is_file()

    @property
    def segmentation_ready(self):
        if not self.masks_path.is_file():
            return False
        if self.segmentation_path is None:
            # Legacy entries keep the retained parts inside parts.json.
            return self.parts_path.is_file()
        return self.segmentation_path.is_file()

    def load_segmentation(self):
        if self.segmentation_path is None:
            return self.load_parts()
        with self.segmentation_path.open("r", encoding="utf-8") as file_obj:
            return json.load(file_obj)

    def save_segmentation(self, payload):
        if self.segmentation_path is None:
            return
        self.entry_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.segmentation_path, payload)

    def set_reference_key(self, reference_key):
        """Select a geometry variant without invalidating VLM/SAM data."""
        valid = reference_key and all(
            char in "0123456789abcdef" for char in reference_key
        )
        if not valid:
            raise ValueError("reference_key must be a nonempty lowercase hex digest")
        self.reference_key = reference_key
        self.reference_path = self.entry_dir / f"reference_{reference_key}.npz"
        legacy_exists = (self.entry_dir / "reference.npz").is_file()
        if not self.reference_ready and legacy_exists:
            print(
                "[semantic_cache] ignoring legacy reference.npz; rebuilding geometry",
                flush=True,
            )

    @property
    def semantic_ready(self):
        return self.vlm_ready and self.segmentation_ready

    @property
    def reference_ready(self):
        return self.reference_path.is_file()

    def load_parts(self):
        with self.parts_path.open("r", encoding="utf-8") as file_obj:
            return json.load(file_obj)

    def save_parts(self, payload):
        self.entry_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.parts_path, payload)

    def load_masks(self):
        with np.load(self.masks_path, allow_pickle=False) as archive:
            names = [str(name) for name in archive["names"].tolist()]
            return {
                name: archive[f"mask_{index:04d}"].astype(np.uint8)
                for index, name in enumerate(names)
            }

    def save_masks(self, masks):
        self.entry_dir.mkdir(parents=True, exist_ok=True)
        names = list(masks)
        arrays = {"names": np.asarray(names, dtype=np.str_)}
        arrays.update({
            f"mask_{index:04d}": _mask_numpy(masks[name])
            for index, name in enumerate(names)
        })
        _atomic_npz(self.masks_path, arrays)

    def load_reference(self, device):
        with np.load(self.reference_path, allow_pickle=False) as archive:
            size = tuple(int(value) for value in archive["size"].tolist())
            return {
                "edge_pts": torch.from_numpy(archive["edge_pts"].copy()).to(device),
                "edge_w": torch.from_numpy(archive["edge_w"].copy()).to(device),
                "D_E": torch.from_numpy(archive["D_E"].copy()).to(device),
                "e_hat": torch.from_numpy(archive["e_hat"].copy()).to(device),
                "edge_mask": archive["edge_mask"].astype(bool),
                "size": size,
            }

    def save_reference(self, reference):
        self.entry_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            "edge_pts": _tensor_numpy(reference["edge_pts"]),
            "edge_w": _tensor_numpy(reference["edge_w"]),
            "D_E": _tensor_numpy(reference["D_E"]),
            "e_hat": _tensor_numpy(reference["e_hat"]),
            "edge_mask": np.asarray(reference["edge_mask"], dtype=bool),
            "size": np.asarray(reference["size"], dtype=np.int64),
        }
        _atomic_npz(self.reference_path, arrays)


def compute_reference_key(layers, size, min_len=15, blur=1.0, rho=2.0,
                          layer_types=None):
    """Hash geometry settings and actual layers, including mask/transform changes."""
    layers = list(layers)
    kinds = (
        list(layer_types) if layer_types is not None
        else ["mask_or_edge"] * len(layers)
    )
    if len(kinds) != len(layers):
        raise ValueError("Each reference layer must have a layer type")
    descriptions = []
    for kind, (mask, weight) in zip(kinds, layers):
        array = np.ascontiguousarray(_tensor_numpy(mask), dtype=bool)
        descriptions.append({"type": kind, "weight": float(weight),
                             "shape": list(array.shape),
                             "mask_hash": hashlib.sha256(array.tobytes()).hexdigest()})
    settings = {"version": 1, "min_len": int(min_len), "blur": float(blur),
                "rho": float(rho), "size": list(size), "layers": descriptions}
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def compute_cache_hash(
    image_path,
    prompt,
    model_id,
    max_parts,
    vlm_seed,
    vlm_temperature,
):
    digest = hashlib.sha256()
    with Path(image_path).open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    settings = {
        "prompt": prompt,
        "model_id": model_id,
        "max_parts": int(max_parts),
        "vlm_seed": int(vlm_seed),
        "vlm_temperature": float(vlm_temperature),
    }
    digest.update(
        json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return digest.hexdigest()


def _mask_numpy(mask):
    array = _tensor_numpy(mask)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    return (array > 0.5).astype(np.uint8)


def _tensor_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temp_file:
        json.dump(payload, temp_file, indent=2, ensure_ascii=False)
        temp_name = temp_file.name
    os.replace(temp_name, path)


def _atomic_npz(path, arrays):
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temp_file:
        np.savez_compressed(temp_file, **arrays)
        temp_name = temp_file.name
    os.replace(temp_name, path)
