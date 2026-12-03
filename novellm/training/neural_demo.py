"""One-batch neural bigram optimization demonstration for M1.3."""

from dataclasses import dataclass

import torch

from novellm.data.pairs import make_next_character_pairs
from novellm.data.vocabulary import CharacterVocabulary
from novellm.models.neural_bigram import NeuralBigramModel, next_character_loss
from scripts.environment import select_device


@dataclass(frozen=True)
class NeuralBigramDemoResult:
    """Observable outcomes from the deliberately small optimization demo."""

    device: str
    vocab_size: int
    embedding_dim: int
    parameter_count: int
    initial_loss: float
    final_loss: float
    parameters_changed: bool
    gradients_finite: bool
    overfit: bool


def run_optimization_demo(
    device: str = "auto",
    steps: int = 150,
    seed: int = 17,
) -> NeuralBigramDemoResult:
    """Overfit a tiny deterministic cyclic sequence using one full batch."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("Optimization steps must be a positive integer.")
    selected_device = select_device(device)
    torch.manual_seed(seed)

    sequence = "abcabcabc"
    vocabulary = CharacterVocabulary.from_text(sequence)
    inputs, targets = make_next_character_pairs(sequence, vocabulary)
    inputs = inputs.to(selected_device)
    targets = targets.to(selected_device)

    model = NeuralBigramModel(vocabulary.size).to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    logits = model(inputs)
    initial_loss_tensor = next_character_loss(logits, targets)
    initial_loss = float(initial_loss_tensor.detach().cpu().item())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        batch_logits = model(inputs)
        loss = next_character_loss(batch_logits, targets)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits = model(inputs)
        final_loss_tensor = next_character_loss(final_logits, targets)
        predictions = final_logits.argmax(dim=1)
        overfit = bool(torch.equal(predictions, targets))
    final_loss = float(final_loss_tensor.detach().cpu().item())
    gradients = [parameter.grad for parameter in model.parameters()]
    gradients_finite = all(
        gradient is not None and bool(torch.isfinite(gradient).all().item())
        for gradient in gradients
    )
    parameters_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    return NeuralBigramDemoResult(
        device=str(selected_device),
        vocab_size=vocabulary.size,
        embedding_dim=model.embedding_dim,
        parameter_count=parameter_count,
        initial_loss=initial_loss,
        final_loss=final_loss,
        parameters_changed=parameters_changed,
        gradients_finite=gradients_finite,
        overfit=overfit,
    )
