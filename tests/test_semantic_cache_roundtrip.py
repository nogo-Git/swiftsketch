"""A cache hit must reproduce the cache miss for table elements.

Regression: the hit path rebuilt the retained parts through the VLM clean-up,
which renamed ``tail_fin`` to ``tail fin`` (no longer matching its mask) and
dropped ``body`` as a banned word. Runs that read the cache then initialized
and built the reference from a subset of the elements.
"""

from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT))

import semantic_init  # noqa: E402
import semantic_pipeline  # noqa: E402
from losses.geo_loss import build_reference  # noqa: E402
from semantic_part_enumerator import (  # noqa: E402
    SemanticComponent, SemanticPartEnumeration,
)
from test_element_source_pipeline import Args  # noqa: E402

SIZE = 96


def _foreground():
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[8:88, 8:88] = 1
    return mask


def _part_mask(index):
    """A disjoint square per element, well inside the outline."""
    row, col = divmod(index, 4)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    top, left = 18 + 18 * row, 18 + 16 * col
    mask[top:top + 10, left:left + 10] = 1
    return mask


class CacheRoundTripTests(unittest.TestCase):
    ENUMERATION = SemanticPartEnumeration.from_components(
        [SemanticComponent("eyes", "fish eyes", 2, 1.0)], raw_text="{}",
    )

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.image_path = Path(self.temp_dir) / "fish_10.png"
        Image.new("RGB", (SIZE, SIZE), "white").save(self.image_path)
        self.segment_calls = 0

    def _segment(self, image, parts, foreground_mask, object_name, part_queries):
        self.segment_calls += 1
        masks = {part: _part_mask(index) for index, part in enumerate(parts)}
        records = {part: {"sam3_present": True} for part in parts}
        return masks, records

    def _prepare(self):
        args = Args(
            self.temp_dir, self.image_path, object_name="fish",
            element_source="all", weight_source="table",
            sam3_confidence_threshold=0.3, union_area_check=True,
        )
        segmenter = mock.Mock()
        segmenter.segment_parts_detailed.side_effect = self._segment
        with mock.patch.object(
            semantic_pipeline, "enumerate_semantic_parts",
            return_value=self.ENUMERATION,
        ), mock.patch.object(
            semantic_pipeline, "_make_segmenter", return_value=segmenter,
        ):
            return semantic_pipeline.prepare_auto_semantic_data(
                args=args, image=Image.new("RGB", (SIZE, SIZE), "white"),
                foreground_mask=_foreground(), device="cpu",
            )

    @staticmethod
    def _initialize(enumeration, masks):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return semantic_init.build_semantic_initial_points(
                mask=_foreground(), total_points=16,
                canvas_width=SIZE, canvas_height=SIZE,
                parts_text=enumeration.parts_text,
                weights_text=enumeration.weights_text,
                part_masks=masks, return_metadata=True,
                return_analysis_contours=True, outline_budget_ratio=0.5,
            )

    @staticmethod
    def _reference(enumeration, part_masks):
        parts = list(part_masks)
        importance = semantic_init.parse_semantic_weights(
            enumeration.weights_text, parts
        )
        layers = sorted(
            ((part_masks[part], 3.0 * importance[part]) for part in parts),
            key=lambda item: item[1],
        )
        return build_reference(layers, size=(SIZE, SIZE), device="cpu")

    def test_hit_reproduces_miss(self):
        miss, miss_masks, _, miss_info = self._prepare()
        hit, hit_masks, _, hit_info = self._prepare()
        self.assertEqual(self.segment_calls, 1)
        self.assertFalse(miss_info["cache_hit"])
        self.assertTrue(hit_info["cache_hit"])

        names = [component.name for component in miss.components]
        # The two identifiers the VLM clean-up used to lose.
        self.assertIn("body", names)
        self.assertIn("tail_fin", names)

        self.assertEqual(hit.parts_text, miss.parts_text)
        self.assertEqual(hit.weights_text, miss.weights_text)
        self.assertEqual(hit.part_queries, miss.part_queries)
        self.assertEqual(set(hit_masks), set(names))

        miss_points, _, miss_parts, miss_loss_masks, _ = self._initialize(
            miss, miss_masks
        )
        hit_points, _, hit_parts, hit_loss_masks, _ = self._initialize(
            hit, hit_masks
        )
        np.testing.assert_array_equal(hit_points, miss_points)
        self.assertEqual(hit_parts, miss_parts)
        self.assertEqual(set(hit_loss_masks), {"outline", *names})

        miss_ref = self._reference(miss, miss_loss_masks)
        hit_ref = self._reference(hit, hit_loss_masks)
        self.assertEqual(
            hit_ref["edge_pts"].shape[0], miss_ref["edge_pts"].shape[0]
        )
        np.testing.assert_array_equal(
            hit_ref["edge_w"].numpy(), miss_ref["edge_w"].numpy()
        )

    def test_saved_components_keep_table_identifiers(self):
        payload = {"parts": [
            {"name": "body", "phrase": "fish body", "count": 1, "weight": 0.6},
            {"name": "tail_fin", "phrase": "fish tail fin", "count": 1,
             "weight": 0.4},
        ]}
        enumeration = SemanticPartEnumeration.from_saved_components(payload)
        self.assertEqual(enumeration.parts_text, "outline,body,tail_fin")
        self.assertEqual(
            enumeration.part_queries,
            {"body": "fish body", "tail_fin": "fish tail fin"},
        )


if __name__ == "__main__":
    unittest.main()
