"""TEED edges of the 1,200 V2 teacher images, made as in tools/swiftsketch_eval.py `refs`
(the npz image masked with its mask, SwiftSketch utils.sketch_utils.create_masked_image;
~/sketch/eval/generate_teed_inputs.py with its defaults), except --device cpu (task 5
uses no GPU).

Output: outputs/tangle_fix/teed_refs/<class>/<sample>.png, teed_input.csv,
        teed/<class>/<class>_<id>_teed.png, teed.csv
Usage: python tools/tangle_fix_teed.py
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tangle_fix/teed_refs"
DATA = ROOT / "outputs/teacher_v2/data"
LIST = ROOT / "outputs/teacher_v2/selection_v2.txt"
QPY = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python"
EVAL = Path.home() / "sketch/eval"
TEED_REPO = Path.home() / "sketch/TEED"


def main():
    sys.path.insert(0, str(ROOT / "SwiftSketch"))
    import utils.sketch_utils as sketch_utils
    rows = []
    for line in LIST.read_text().splitlines():
        if not line.strip():
            continue
        cls, name = line.split()[:2]
        stem = Path(name).stem
        path = OUT / cls / f"{stem}.png"
        if not path.exists():
            entry = sketch_utils.load_entry(str(DATA / cls / name))
            path.parent.mkdir(parents=True, exist_ok=True)
            sketch_utils.create_masked_image(entry["image"], entry["mask"]).save(path)
        rows.append({"reference_image": str(path.resolve()), "class_name": cls, "sample_id": stem[len(cls) + 1:]})
    csv_path = OUT / "teed_input.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if all((OUT / "teed" / r["class_name"] / f"{r['class_name']}_{r['sample_id']}_teed.png").exists() for r in rows):
        print("TEED already there")
        return 0
    subprocess.run([QPY, str(EVAL / "generate_teed_inputs.py"), "--input-csv", str(csv_path),
                    "--output-dir", str(OUT / "teed"), "--output-csv", str(OUT / "teed.csv"),
                    "--teed-repo", str(TEED_REPO), "--device", "cpu"], check=True, cwd=EVAL,
                   env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
