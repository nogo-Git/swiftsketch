"""Opt-in real GPU regression; never updates the golden automatically.

SWIFTSKETCH_GPU_TESTS=1 conda run -n mysketch_env python -m unittest discover \
    -s tests -p test_optimization_smoke.py
"""

import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/elephant_2_16_iter20.npy"


def svg_control_points(path):
    points = []
    for element in ET.parse(path).getroot().iter("{http://www.w3.org/2000/svg}path"):
        values = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", element.attrib["d"])
        if len(values) != 8:
            raise ValueError("Expected a single cubic path with four control points")
        points.append(np.asarray(values, dtype=np.float32).reshape(4, 2))
    return np.stack(points)


@unittest.skipUnless(os.environ.get("SWIFTSKETCH_GPU_TESTS") == "1", "set SWIFTSKETCH_GPU_TESTS=1 to run GPU regression")
class OptimizationSmokeTests(unittest.TestCase):
    def test_elephant_matches_prechange_golden(self):
        import torch
        self.assertTrue(torch.cuda.is_available(), "GPU tests explicitly requested but CUDA unavailable")
        self.assertTrue(GOLDEN.is_file(), "Generate golden from the documented prechange revision")
        baseline = ROOT / "ControlSketch/output_sketches/outputs_cov"
        meta_path = baseline / "elephant/elephant_2/elephant_2_16_strokes/meta.json"
        meta = json.loads(meta_path.read_text())
        with tempfile.TemporaryDirectory(prefix="element-smoke-") as temporary:
            output = Path(temporary)
            entry = baseline / "cache" / meta["cache_hash"]
            shutil.copytree(entry, output / "cache" / meta["cache_hash"])
            command = [sys.executable, "object_sketching.py",
                       "--target", str(ROOT / "SDXL_samples/elephant/elephant_2.npz"),
                       "--output_dir", str(output / "results"),
                       "--cache_dir", str(output / "cache"),
                       "--num_iter", "20", "--num_strokes", "16", "--seed", "0",
                       "--object_name", "elephant", "--init_placement", "semantic",
                       "--semantic_parts", "auto", "--semantic_fallback", "error",
                       "--save_svg_in_dict", "0", "--geo_anchor_weight", "0",
                       "--geo_hold", "0.3", "--geo_pos_weight", "0.1",
                       "--geo_cov_weight", "0.1", "--geo_decay", "0.3",
                       "--grad_log", "true", "--grad_log_every", "1"]
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            result = subprocess.run(command, cwd=ROOT / "ControlSketch", env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout[-5000:])
            self.assertIn(f"[semantic_cache] hit={meta['cache_hash']}", result.stdout)
            run = output / "results/elephant_2/elephant_2_16_strokes"
            actual = svg_control_points(run / "final_svg.svg")
            np.testing.assert_allclose(actual, np.load(GOLDEN), atol=1e-3, rtol=1e-4)
            with (run / "grad_log.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for name in ("disp_all", "disp_surface", "g_pos", "g_cov", "g_tan", "g_anc", "edge_w_sum", "edge_nnz"):
                self.assertNotEqual(rows[0][name], "", name)
            for row in rows[1:]:
                self.assertEqual(row["disp_all"], "")
                self.assertEqual(row["edge_w_sum"], "")
            self.assertEqual(json.loads((run / "meta.json").read_text())["Q"], meta["Q"])


if __name__ == "__main__":
    unittest.main()
