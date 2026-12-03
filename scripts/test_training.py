"""Run a tiny synthetic PyTorch training loop as an M0 smoke test."""

from __future__ import annotations

import argparse
from typing import List

import torch
from torch import nn

from scripts.environment import select_device


def training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Perform one cross-entropy training step and validate loss/gradients."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = nn.functional.cross_entropy(logits, targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Training loss is not finite.")
    loss.backward()
    gradients: List[torch.Tensor] = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    if not gradients:
        raise RuntimeError("Training step produced no gradients.")
    if any(not torch.isfinite(gradient).all().item() for gradient in gradients):
        raise RuntimeError("Training step produced non-finite gradients.")
    optimizer.step()
    return float(loss.detach().cpu().item())


def run_training(device_name: str = "auto", steps: int = 5) -> List[float]:
    """Train a small randomly initialized classifier on synthetic examples."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    device = select_device(device_name)
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    inputs = torch.randn(12, 8, device=device)
    targets = torch.randint(0, 4, (12,), device=device)
    losses = [training_step(model, optimizer, inputs, targets) for _ in range(steps)]
    return losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    device = select_device(args.device)
    losses = run_training(str(device), args.steps)
    print("Miniature training verification: PASS")
    print("Device: {}".format(device))
    print("Steps: {}".format(len(losses)))
    print("Losses: {}".format(", ".join("{:.6f}".format(loss) for loss in losses)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
