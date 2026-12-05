"""AdamW construction for the assembled NovelLM model."""

from __future__ import annotations

from typing import List

import torch
from torch import nn

from novellm.training.transformer_config import TransformerTrainingConfig


def unique_trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return each trainable parameter object exactly once.

    PyTorch already deduplicates shared parameters in ``parameters()``, but the
    explicit identity check makes the tied input/output embedding guarantee
    local and testable.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    parameters: List[nn.Parameter] = []
    seen = set()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        parameters.append(parameter)
    return parameters


def build_adamw_optimizer(
    model: nn.Module,
    config: TransformerTrainingConfig,
) -> torch.optim.AdamW:
    """Build AdamW with the model's unique parameters and configured settings."""
    if not isinstance(config, TransformerTrainingConfig):
        raise TypeError("config must be a TransformerTrainingConfig.")
    parameters = unique_trainable_parameters(model)
    if not parameters:
        raise ValueError("The model has no trainable parameters.")
    return torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
    )
