"""--geo_reference elements: K-Means places the strokes, the elements the loss.

The ablation must differ from D0b only in the initialization, so the element
masks reaching the geometry reference have to be the ones D0b builds, and the
initial points the ones plain K-Means builds.
"""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import config  # noqa: E402
import painter_params  # noqa: E402
import semantic_pipeline  # noqa: E402
from semantic_part_enumerator import (  # noqa: E402
    SemanticComponent, SemanticPartEnumeration,
)

SIZE = 64


def _box(top, left, size=12):
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[top:top + size, left:left + size] = 1
    return mask


def _painter(init_placement, geo_reference):
    painter = painter_params.Painter.__new__(painter_params.Painter)
    torch.nn.Module.__init__(painter)
    mask = torch.zeros(SIZE, SIZE)
    mask[8:56, 8:56] = 1
    painter.args = types.SimpleNamespace(
        init_placement=init_placement, geo_reference=geo_reference,
        semantic_parts="auto", semantic_weights="", semantic_fallback="error",
        outline_budget_ratio=0.5, input_image=None,
        output_dir=tempfile.mkdtemp(),
    )
    painter.mask = mask
    painter.attention_map = torch.rand(SIZE, SIZE)
    painter.num_paths = 8
    painter.canvas_width = painter.canvas_height = SIZE
    painter.device = "cpu"
    painter.semantic_part_masks = {}
    painter.semantic_stroke_parts = None
    painter.semantic_part_contours = None
    return painter


class GeoReferenceElementsTests(unittest.TestCase):
    ENUMERATION = SemanticPartEnumeration.from_components([
        SemanticComponent("ears", "rabbit ears", 1, 0.6),
        SemanticComponent("eyes", "rabbit eyes", 1, 0.4),
    ])
    MASKS = {"ears": _box(16, 16), "eyes": _box(34, 30)}
    KMEANS = np.array([[10.0 + i, 20.0] for i in range(8)])

    def _run(self, init_placement, geo_reference):
        painter = _painter(init_placement, geo_reference)
        prepared = (self.ENUMERATION, dict(self.MASKS), None, {"cache_hit": True})
        with mock.patch.object(
            semantic_pipeline, "prepare_auto_semantic_data", return_value=prepared,
        ) as prepare, mock.patch.object(
            painter_params.Painter, "get_points_smart_clustering",
            return_value=(self.KMEANS.copy(), np.zeros((SIZE, SIZE, 3))),
        ) as kmeans, mock.patch.object(
            painter_params.Painter, "_prepare_semantic_sdt_maps",
        ):
            painter.set_attention_threshold_map()
        return painter, prepare, kmeans

    def test_elements_reach_the_reference_but_kmeans_places_the_points(self):
        painter, prepare, kmeans = self._run("kmeans", "elements")
        prepare.assert_called_once()
        kmeans.assert_called_once()
        np.testing.assert_array_equal(painter.inds, self.KMEANS)
        self.assertEqual(set(painter.semantic_part_masks), {"outline", "ears", "eyes"})
        self.assertIsNone(painter.semantic_stroke_parts)
        self.assertEqual(
            painter.semantic_weights_text, self.ENUMERATION.weights_text
        )

    def test_the_reference_masks_match_the_semantic_initialization(self):
        ablation, _, _ = self._run("kmeans", "elements")
        semantic, _, kmeans = self._run("semantic", "auto")
        kmeans.assert_not_called()
        self.assertEqual(
            set(ablation.semantic_part_masks), set(semantic.semantic_part_masks)
        )
        for name, mask in semantic.semantic_part_masks.items():
            np.testing.assert_array_equal(ablation.semantic_part_masks[name], mask)
        self.assertEqual(ablation.semantic_weights_text, semantic.semantic_weights_text)

    def test_plain_kmeans_builds_no_element_reference(self):
        painter, prepare, kmeans = self._run("kmeans", "auto")
        prepare.assert_not_called()
        kmeans.assert_called_once()
        self.assertEqual(painter.semantic_part_masks, {})

    def test_the_flag_is_parsed(self):
        from PIL import Image

        target = Path(tempfile.mkdtemp()) / "x.png"
        Image.new("RGB", (8, 8), "white").save(target)
        with mock.patch.object(sys, "argv", [
            "object_sketching.py", "--target", str(target),
            "--output_dir", tempfile.mkdtemp(), "--geo_reference", "elements",
        ]):
            args = config.parse_arguments()
        self.assertEqual(args.geo_reference, "elements")
        self.assertEqual(args.duplicate_mask_iou, 0.9)


if __name__ == "__main__":
    unittest.main()
