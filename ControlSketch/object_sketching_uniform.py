"""object_sketching.py with every element at the same weight (review condition C2).

The proposed method takes each element's weight from the class weight table
(semantic_pipeline._raw_weights), keeps the largest weight of a duplicate group
and renormalises over the elements left. Here the raw weight of every target is
1, so after the exclusion and the duplicate merge each of the K remaining
elements gets w_k = 1/K. The same weights drive both the stroke allocation and
the coverage weight of the geometry reference, as in the proposed method; the
element set, the masks and every other argument are unchanged. An element the
VLM named that the table does not list (weight 0 in the proposed method) also
gets 1/K.

Usage: python object_sketching_uniform.py <object_sketching.py arguments>
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import semantic_pipeline  # noqa: E402


def _uniform_raw_weights(targets, weight_source, qwen_components):
    return {target["element_id"]: 1.0 for target in targets}


semantic_pipeline._raw_weights = _uniform_raw_weights

if __name__ == "__main__":
    sys.argv[0] = str(HERE / "object_sketching.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
