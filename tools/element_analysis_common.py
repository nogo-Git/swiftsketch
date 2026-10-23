"""Read-only joins shared by the element-recovery measurements."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "ControlSketch/output_sketches/outputs_cov"
DEFAULT_EVAL = Path.home() / "sketch/eval"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def discover_runs(runs_root):
    """Dedupe stroke budgets, rejecting conflicting image-to-cache mappings."""
    runs = {}
    for path in sorted(Path(runs_root).glob("*/*/*/meta.json")):
        meta = read_json(path)
        image = Path(meta["input_image_path"])
        key = (image.parent.name, image.stem)
        if key in runs:
            if runs[key]["cache_hash"] != meta["cache_hash"]:
                raise ValueError(f"Conflicting cache hashes for {key}")
            runs[key]["run_dirs"].append(path.parent)
        else:
            runs[key] = dict(meta, run_dirs=[path.parent])
    if not runs:
        raise ValueError(f"No run meta.json files in {runs_root}")
    return runs


def detail_key(detail):
    class_name = detail["class_name"]
    # Image paths contain the sample directory even when detail filenames differ.
    for field in ("reference_image", "sketch_image"):
        for part in reversed(Path(detail.get(field, "")).parts):
            stem = Path(part).stem
            prefix = class_name + "_"
            if stem.startswith(prefix):
                suffix = stem[len(prefix):]
                sample_id = suffix.split("_")[0]
                if sample_id.isdigit():
                    return class_name, prefix + sample_id
    raise ValueError(f"Cannot resolve sample: {detail.get('reference_image')}")


def write_csv(path, rows, fields=None):
    path = Path(path)
    rows = list(rows)
    if fields is None:
        if not rows:
            raise ValueError(f"No rows for {path}")
        fields = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
