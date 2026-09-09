"""Record the machine a measurement ran on.

SAM3 scores shift by a few thousandths between GPU models under bf16, which is
enough to flip a detection sitting on a filter boundary. Comparisons across
runs are only exact when the runs share a host, so every measurement carries
the machine it came from.
"""

import os
import platform
import subprocess


def _gpu_names():
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def _driver_version():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def describe(visible_devices=None):
    """Machine fingerprint for a measurement's metadata."""
    if visible_devices is None:
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = _gpu_names()
    selected = gpus
    if visible_devices:
        indices = [
            part.strip() for part in str(visible_devices).split(",")
            if part.strip().isdigit()
        ]
        selected = [gpus[int(i)] for i in indices if int(i) < len(gpus)]
    info = {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "cuda_visible_devices": visible_devices,
        "gpus_present": gpus,
        "gpus_used": selected,
        "driver_version": _driver_version(),
        "recorded": "at_run_time",
    }
    try:
        import torch
        info["torch"] = torch.__version__
    except ImportError:
        info["torch"] = None
    return info
