"""Tests for environment reporting and explicit device selection."""

import pytest
import torch

from scripts.environment import environment_info, select_device
from scripts.check_environment import verify_cpu, verify_mps


def test_environment_detection_reports_runtime() -> None:
    info = environment_info()
    assert info["python_version"]
    assert info["torch_version"] == torch.__version__
    assert info["architecture"]
    assert isinstance(info["mps_built"], bool)
    assert isinstance(info["mps_available"], bool)


def test_device_selection_cpu_and_auto() -> None:
    assert select_device("cpu") == torch.device("cpu")
    expected = "mps" if torch.backends.mps.is_available() else "cpu"
    assert select_device("auto") == torch.device(expected)


def test_explicit_unavailable_mps_is_not_cpu_fallback() -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available on this host")
    with pytest.raises(RuntimeError, match="explicitly requested"):
        select_device("mps")


def test_invalid_device_fails() -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("cuda")


def test_cpu_tensor_operations_and_gradients() -> None:
    verify_cpu()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS hardware/runtime unavailable")
def test_mps_tensor_operations_and_gradients() -> None:
    verify_mps()


def test_unavailable_mps_verification_reports_unavailable() -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available on this host")
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        verify_mps()
