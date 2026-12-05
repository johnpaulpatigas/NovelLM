"""Seeding and serializable random-number-generator state helpers.

Reproducibility is best-effort.  Seeding makes a run repeatable when the same
software, hardware, data order, and operations are used.  It cannot make CPU and
MPS kernels bitwise identical, and some MPS operators may not support PyTorch's
deterministic-algorithms mode.  These limitations are documented in
``docs/transformer-training.md``.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional

import torch

try:  # NumPy is present in the development environment but remains optional.
    import numpy as _numpy
except ImportError:  # pragma: no cover - exercised only without NumPy installed
    _numpy = None


DETERMINISM_LIMITATIONS = (
    "Seeds control random initialization, data shuffling, and dropout draws, "
    "but they do not guarantee bitwise-identical results across devices, "
    "PyTorch versions, or operating systems. CPU and MPS kernels differ.",
    "MPS may not implement every deterministic algorithm or may execute some "
    "operations nondeterministically. Exact MPS resume equivalence is not "
    "promised.",
    "Changing batch grouping, gradient accumulation, or the number of processes "
    "can change floating-point summation order and therefore the last digits of "
    "losses and parameters.",
)


def _mps_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
    )


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, PyTorch CPU, and available MPS generators."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    random.seed(seed)
    if _numpy is not None:
        _numpy.random.seed(seed)
    torch.manual_seed(seed)
    if _mps_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    if deterministic:
        # Best effort. Some MPS kernels do not provide deterministic variants.
        torch.use_deterministic_algorithms(True)


def _numpy_state_to_dict() -> Optional[Dict[str, Any]]:
    if _numpy is None:
        return None
    state = _numpy.random.get_state()
    if not isinstance(state, tuple) or len(state) != 5:
        raise ValueError("NumPy returned an unexpected random-generator state.")
    name, keys, position, has_gauss, cached_gaussian = state
    return {
        "name": str(name),
        "keys": [int(key) for key in keys],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _numpy_state_from_dict(payload: Any) -> Optional[Any]:
    if _numpy is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint NumPy RNG state must be an object.")
    keys = payload.get("keys")
    if not isinstance(keys, list) or len(keys) != 624:
        raise ValueError("Checkpoint NumPy RNG key state is malformed.")
    if any(not isinstance(key, int) or isinstance(key, bool) for key in keys):
        raise ValueError("Checkpoint NumPy RNG keys must be integers.")
    name = payload.get("name")
    position = payload.get("position")
    has_gauss = payload.get("has_gauss")
    cached_gaussian = payload.get("cached_gaussian")
    if not isinstance(name, str) or not name:
        raise ValueError("Checkpoint NumPy RNG generator name is malformed.")
    if not isinstance(position, int) or isinstance(position, bool):
        raise ValueError("Checkpoint NumPy RNG position is malformed.")
    if not isinstance(has_gauss, int) or isinstance(has_gauss, bool):
        raise ValueError("Checkpoint NumPy RNG Gaussian flag is malformed.")
    if not isinstance(cached_gaussian, (int, float)) or isinstance(
        cached_gaussian, bool
    ):
        raise ValueError("Checkpoint NumPy RNG cached Gaussian is malformed.")
    return (
        name,
        _numpy.array(keys, dtype=_numpy.uint32),
        position,
        has_gauss,
        float(cached_gaussian),
    )


def capture_rng_state() -> Dict[str, Any]:
    """Return serializable Python, NumPy, CPU, and optional MPS RNG state."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _numpy_state_to_dict(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_mps": None,
    }
    if _mps_available() and hasattr(torch.mps, "get_rng_state"):
        state["torch_mps"] = torch.mps.get_rng_state().cpu().clone()
    return state


def restore_rng_state(state: Dict[str, Any], *, device: str = "auto") -> None:
    """Restore RNG state captured by :func:`capture_rng_state`."""
    if not isinstance(state, dict):
        raise ValueError("Checkpoint RNG state must be an object.")
    if "python" not in state:
        raise ValueError("Checkpoint is missing the Python RNG state.")
    torch_cpu = state.get("torch_cpu")
    if not isinstance(torch_cpu, torch.Tensor):
        raise ValueError("Checkpoint is missing the PyTorch CPU RNG state.")
    try:
        random.setstate(state["python"])
        numpy_state = _numpy_state_from_dict(state.get("numpy"))
        if numpy_state is not None:
            _numpy.random.set_state(numpy_state)
        torch.set_rng_state(torch_cpu.cpu())
        mps_state = state.get("torch_mps")
        if (
            mps_state is not None
            and _mps_available()
            and hasattr(torch.mps, "set_rng_state")
            and str(device).startswith("mps")
        ):
            if not isinstance(mps_state, torch.Tensor):
                raise ValueError("Checkpoint MPS RNG state must be a tensor.")
            torch.mps.set_rng_state(mps_state.cpu())
    except (TypeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(
            "Checkpoint contains an invalid random-number-generator state."
        ) from exc
