"""Small helpers for reporting platform and selecting a PyTorch device."""

from __future__ import annotations

import platform
import sys
from typing import Dict, Union

import torch


def environment_info() -> Dict[str, Union[str, bool]]:
    """Return runtime versions and MPS build/availability information."""
    mps_built = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built())
    mps_available = bool(mps_built and torch.backends.mps.is_available())
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "mps_built": mps_built,
        "mps_available": mps_available,
    }


def select_device(requested: str = "auto") -> torch.device:
    """Select CPU, available MPS, or validate an explicit device request."""
    if requested == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was explicitly requested but is not available in this PyTorch runtime.")
        return torch.device("mps")
    raise ValueError("Unsupported device {!r}; choose 'auto', 'cpu', or 'mps'.".format(requested))


def runtime_summary() -> str:
    """Format the relevant runtime values for human-readable reports."""
    info = environment_info()
    return "\n".join(
        (
            "Python: {} ({})".format(info["python_version"], sys.executable),
            "PyTorch: {}".format(info["torch_version"]),
            "Platform: {}".format(info["platform"]),
            "Architecture: {}".format(info["architecture"]),
            "MPS built into PyTorch: {}".format(info["mps_built"]),
            "MPS available: {}".format(info["mps_available"]),
        )
    )
