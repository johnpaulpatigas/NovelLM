"""Autoregressive sampling for the neural character bigram."""

import math
from typing import Optional

import torch
from torch import Tensor

from novellm.data.vocabulary import CharacterVocabulary
from novellm.models.neural_bigram import NeuralBigramModel


@torch.no_grad()
def generate_neural_text(
    model: NeuralBigramModel,
    vocabulary: CharacterVocabulary,
    start_character: str,
    length: int,
    temperature: float = 1.0,
    seed: Optional[int] = None,
) -> str:
    """Generate up to ``length`` characters, including the starting character."""
    if not isinstance(length, int) or isinstance(length, bool) or length < 0:
        raise ValueError("Generation length must be a non-negative integer.")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise ValueError("Temperature must be a finite number greater than zero.")
    try:
        valid_temperature = math.isfinite(float(temperature)) and temperature > 0
    except OverflowError:
        valid_temperature = False
    if not valid_temperature:
        raise ValueError("Temperature must be a finite number greater than zero.")
    if model.vocab_size != vocabulary.size:
        raise ValueError("Model vocabulary size does not match the supplied character vocabulary.")
    if not isinstance(start_character, str) or len(start_character) != 1:
        raise ValueError("Starting character must be exactly one character.")
    try:
        start_id = vocabulary.encode(start_character)[0]
    except ValueError as exc:
        raise ValueError(
            "Starting character {!r} is not in the vocabulary.".format(start_character)
        ) from exc
    if length == 0:
        return ""

    model_device = next(model.parameters()).device
    generator = torch.Generator(device=model_device)
    if seed is not None:
        generator.manual_seed(seed)
    current_id = torch.tensor([start_id], dtype=torch.long, device=model_device)
    generated = [start_id]
    while len(generated) < length:
        logits = model(current_id) / float(temperature)
        probabilities = torch.softmax(logits, dim=-1)
        next_id_tensor: Tensor = torch.multinomial(
            probabilities[0], num_samples=1, generator=generator
        )
        next_id = int(next_id_tensor.item())
        generated.append(next_id)
        current_id = next_id_tensor.to(dtype=torch.long).reshape(1)
    return vocabulary.decode(generated)
