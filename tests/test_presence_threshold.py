"""Replaying SAM3 presence at a different threshold from the stored detections."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "ControlSketch"))

from sweep_presence_threshold import DEFAULT_INPUT, presence_at  # noqa: E402

RECOVERY_T050 = ROOT / "outputs/analysis/element_recovery_t050"
# Both were measured on the same host, so the replay must agree exactly. The
# current element_recovery run is on different hardware, where bf16 scores
# shift by a few thousandths and a detection sitting on a filter boundary can
# flip; that comparison belongs in the report, not in an exactness test.
RECOVERY_T020 = ROOT / "outputs/analysis/element_recovery_t020"


def detection(index, score, ok_min=True, ok_max=True):
    return {
        "index": index, "score": score, "area": 100, "area_ratio": 0.2,
        "passes_min_area": ok_min, "passes_max_area_ratio": ok_max,
    }


class PresenceAtTests(unittest.TestCase):
    def test_a_detection_below_the_threshold_does_not_count(self):
        self.assertEqual(presence_at([detection(0, 0.4)], 0.5, 4), (False, 0))
        self.assertEqual(presence_at([detection(0, 0.6)], 0.5, 4), (True, 1))

    def test_instances_count_only_masks_that_clear_both_filters(self):
        detections = [
            detection(0, 0.9),
            detection(1, 0.8, ok_min=False),
            detection(2, 0.7, ok_max=False),
            detection(3, 0.6),
        ]
        self.assertEqual(presence_at(detections, 0.5, 4), (True, 2))

    def test_the_cap_walks_query_order_not_score_order(self):
        """A high scorer late in the query order can fall outside the cap."""
        detections = [
            detection(0, 0.55, ok_min=False),
            detection(1, 0.55, ok_min=False),
            detection(9, 0.99),
        ]
        self.assertEqual(presence_at(detections, 0.5, 2), (False, 0))
        self.assertEqual(presence_at(detections, 0.5, 3), (True, 1))

    def test_lowering_the_threshold_can_push_a_good_mask_out_of_the_cap(self):
        detections = [
            detection(0, 0.3, ok_min=False),
            detection(1, 0.9),
        ]
        self.assertEqual(presence_at(detections, 0.5, 1), (True, 1))
        self.assertEqual(presence_at(detections, 0.2, 1), (False, 0))

    def test_no_detections_means_absent(self):
        self.assertEqual(presence_at([], 0.5, 4), (False, 0))


class ReplayAgreementTests(unittest.TestCase):
    """The replay must reproduce a measurement run made at that threshold."""

    def test_replay_at_050_matches_the_independent_050_run(self):
        if not RECOVERY_T050.is_dir() or not RECOVERY_T020.is_dir():
            self.skipTest("recovery measurements are not available on this host")
        reference = {}
        for path in sorted(RECOVERY_T050.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for element in payload["elements"]:
                reference[
                    (payload["class"], payload["image_id"], element["element_id"])
                ] = (element["sam3_present"], element["n_instances"])
        self.assertTrue(reference)
        compared = 0
        for path in sorted(RECOVERY_T020.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for element in payload["elements"]:
                key = (
                    payload["class"], payload["image_id"], element["element_id"]
                )
                if key not in reference:
                    continue
                compared += 1
                self.assertEqual(
                    presence_at(element["detections"], 0.5, 4),
                    reference[key],
                    f"replay disagrees for {key}",
                )
        self.assertGreater(compared, 400)


if __name__ == "__main__":
    unittest.main()
