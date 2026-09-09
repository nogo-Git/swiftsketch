"""The machine fingerprint attached to every measurement."""

from pathlib import Path
import json
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

import run_environment  # noqa: E402

MEASUREMENTS = (
    "element_recovery", "element_recovery_t020", "element_recovery_t050",
)


class DescribeTests(unittest.TestCase):
    def test_it_names_the_machine_and_the_gpus(self):
        info = run_environment.describe(visible_devices=None)
        for key in ("hostname", "kernel", "gpus_present", "gpus_used",
                    "driver_version", "torch", "recorded"):
            self.assertIn(key, info)
        self.assertEqual(info["recorded"], "at_run_time")
        self.assertTrue(info["hostname"])

    def test_cuda_visible_devices_selects_the_gpus_used(self):
        with mock.patch.object(
            run_environment, "_gpu_names",
            return_value=["GPU-A", "GPU-B", "GPU-C"],
        ):
            info = run_environment.describe(visible_devices="2")
            self.assertEqual(info["gpus_used"], ["GPU-C"])
            self.assertEqual(info["gpus_present"], ["GPU-A", "GPU-B", "GPU-C"])

    def test_an_out_of_range_index_is_dropped_rather_than_raising(self):
        with mock.patch.object(
            run_environment, "_gpu_names", return_value=["GPU-A"],
        ):
            self.assertEqual(
                run_environment.describe(visible_devices="0,5")["gpus_used"],
                ["GPU-A"],
            )

    def test_a_machine_without_nvidia_smi_still_describes_itself(self):
        with mock.patch.object(run_environment, "_gpu_names", return_value=[]), \
             mock.patch.object(run_environment, "_driver_version", return_value=None):
            info = run_environment.describe(visible_devices=None)
            self.assertEqual(info["gpus_present"], [])
            self.assertIsNone(info["driver_version"])


class RecordedMeasurementTests(unittest.TestCase):
    def test_every_measurement_names_the_host_it_ran_on(self):
        for name in MEASUREMENTS:
            root = ROOT / "outputs/analysis" / name
            if not root.is_dir():
                self.skipTest(f"{name} is not available on this host")
            for path in sorted(root.glob("*.json")):
                with self.subTest(name, image=path.stem):
                    host = json.loads(path.read_text(encoding="utf-8"))["host"]
                    self.assertIn(
                        host["recorded"], {"at_run_time", "retrospective"}
                    )
                    self.assertTrue(host["gpus_used"])

    def test_the_two_old_runs_share_a_host_and_the_third_does_not(self):
        """Only same-host runs may be compared detection by detection."""
        roots = {
            name: ROOT / "outputs/analysis" / name for name in MEASUREMENTS
        }
        if not all(path.is_dir() for path in roots.values()):
            self.skipTest("recovery measurements are not available on this host")
        labels = {}
        for name, root in roots.items():
            host = json.loads(
                sorted(root.glob("*.json"))[0].read_text(encoding="utf-8")
            )["host"]
            labels[name] = host.get("label") or host.get("hostname")
        self.assertEqual(labels["element_recovery_t020"],
                         labels["element_recovery_t050"])
        self.assertNotEqual(labels["element_recovery"],
                            labels["element_recovery_t050"])


if __name__ == "__main__":
    unittest.main()
