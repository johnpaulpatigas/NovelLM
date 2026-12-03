"""Report CPU and MPS tensor/autograd verification results."""

from __future__ import annotations

import torch

from scripts.environment import environment_info, runtime_summary


def verify_cpu() -> None:
    """Run an independent CPU tensor and gradient check."""
    left = torch.randn(3, 4, device="cpu", requires_grad=True)
    right = torch.randn(4, 2, device="cpu", requires_grad=True)
    loss = (left @ right).square().mean()
    loss.backward()
    if not torch.isfinite(loss).item():
        raise RuntimeError("CPU check produced a non-finite loss.")
    if left.grad is None or right.grad is None:
        raise RuntimeError("CPU check did not produce gradients.")
    if not torch.isfinite(left.grad).all().item() or not torch.isfinite(right.grad).all().item():
        raise RuntimeError("CPU check produced non-finite gradients.")


def verify_mps() -> None:
    """Run matrix multiplication, loss, autograd, and sync strictly on MPS."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available; no CPU fallback was attempted.")
    left = torch.randn(3, 4, device="mps", requires_grad=True)
    right = torch.randn(4, 2, device="mps", requires_grad=True)
    loss = (left @ right).square().mean()
    loss.backward()
    torch.mps.synchronize()
    if not torch.isfinite(loss).item():
        raise RuntimeError("MPS check produced a non-finite loss.")
    if left.grad is None or right.grad is None:
        raise RuntimeError("MPS check did not produce gradients.")
    if not torch.isfinite(left.grad).all().item() or not torch.isfinite(right.grad).all().item():
        raise RuntimeError("MPS check produced non-finite gradients.")


def main() -> int:
    print(runtime_summary())
    failures = 0
    try:
        verify_cpu()
        print("CPU tensor and gradient verification: PASS")
    except Exception as exc:  # Report runtime/device errors without hiding them.
        failures += 1
        print("CPU tensor and gradient verification: FAIL ({})".format(exc))

    info = environment_info()
    if info["mps_available"]:
        try:
            verify_mps()
            print("MPS tensor, loss, backward, finite gradients, and sync: PASS")
        except Exception as exc:  # MPS can be present while an operation still fails.
            failures += 1
            print("MPS tensor verification: FAIL ({})".format(exc))
    else:
        print("MPS tensor verification: UNAVAILABLE (not run; no CPU fallback)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
