"""Apple Silicon MPS training throughput helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch

from novellm.dataset import PreparedDataset
from novellm.model import NovelLM, TransformerConfig
from scripts.environment import select_device


def apply_mps_runtime_optimizations() -> None:
    """Apply safe PyTorch runtime knobs for Apple GPU training."""
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "empty_cache")
    ):
        torch.mps.empty_cache()


def mps_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def probe_max_micro_batch(
    model: NovelLM,
    *,
    seq_width: int,
    pad_token_id: int,
    device: str = "mps",
    upper_bound: int = 128,
) -> int:
    """Find the largest micro-batch that survives one forward/backward step."""
    if not isinstance(model, NovelLM):
        raise TypeError("model must be a NovelLM instance.")
    if upper_bound < 1:
        raise ValueError("upper_bound must be a positive integer.")
    target = select_device(device)
    if target.type != "mps":
        return 1

    model = model.to(target)
    model.train()
    best = 1
    lo = 1
    hi = int(upper_bound)
    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            apply_mps_runtime_optimizations()
            input_ids = torch.full(
                (mid, seq_width), pad_token_id, dtype=torch.long, device=target
            )
            attention_mask = torch.ones(
                (mid, seq_width), dtype=torch.long, device=target
            )
            logits = model(input_ids, attention_mask=attention_mask)
            loss = logits.sum()
            model.zero_grad(set_to_none=True)
            loss.backward()
            model.zero_grad(set_to_none=True)
            best = mid
            lo = mid + 1
        except RuntimeError:
            hi = mid - 1
    model.zero_grad(set_to_none=True)
    return best


def recommend_mps_training_batching(
    *,
    probed_micro_batch: int,
    effective_batch_target: int = 112,
    safety_ratio: float = 0.85,
) -> Dict[str, int]:
    """Pick micro-batch and accumulation steps for a target effective batch size."""
    if probed_micro_batch < 1:
        raise ValueError("probed_micro_batch must be positive.")
    if effective_batch_target < 1:
        raise ValueError("effective_batch_target must be positive.")
    if not 0.0 < safety_ratio <= 1.0:
        raise ValueError("safety_ratio must be in (0, 1].")

    batch_cap = max(1, int(math.floor(probed_micro_batch * safety_ratio)))
    batch_size = min(batch_cap, effective_batch_target)
    while batch_size > 1 and effective_batch_target % batch_size != 0:
        batch_size -= 1
    accumulation = max(1, int(round(effective_batch_target / float(batch_size))))
    effective = batch_size * accumulation
    return {
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": effective,
    }


def build_probe_model(
    dataset: PreparedDataset,
    model_config: Optional[TransformerConfig | NovelLM],
) -> NovelLM:
    if model_config is None:
        from novellm.training.transformer_engine import transformer_model_config

        config = transformer_model_config(dataset)
    elif isinstance(model_config, TransformerConfig):
        config = model_config
    elif isinstance(model_config, NovelLM):
        return model_config
    else:
        raise TypeError("model_config must be a NovelLM, TransformerConfig, or None.")
    return NovelLM(config)


def mps_training_profile(
    dataset: PreparedDataset,
    model_config: Optional[TransformerConfig] = None,
    *,
    effective_batch_target: int = 112,
) -> Dict[str, Any]:
    """Probe this machine and return recommended MPS training batch settings."""
    if not mps_available():
        raise RuntimeError("MPS is not available in this PyTorch runtime.")
    model = build_probe_model(dataset, model_config)
    probed = probe_max_micro_batch(
        model,
        seq_width=dataset.config.context_length,
        pad_token_id=dataset.pad_token_id,
    )
    batching = recommend_mps_training_batching(
        probed_micro_batch=probed,
        effective_batch_target=effective_batch_target,
    )
    micro_batches = int(
        math.ceil(dataset.train.sequence_count / float(batching["batch_size"]))
    )
    updates_per_epoch = int(
        math.ceil(
            micro_batches / float(batching["gradient_accumulation_steps"])
        )
    )
    return {
        "probed_max_micro_batch": probed,
        **batching,
        "micro_batches_per_epoch": micro_batches,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "context_length": dataset.config.context_length,
        "train_sequences": dataset.train.sequence_count,
    }