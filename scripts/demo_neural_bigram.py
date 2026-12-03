"""Run a tiny neural bigram optimization and sample-corpus demonstration."""

import argparse

import torch

from novellm.data.corpus import load_sample_corpus
from novellm.data.pairs import make_next_character_pairs
from novellm.data.vocabulary import CharacterVocabulary
from novellm.generation.neural_bigram import generate_neural_text
from novellm.models.neural_bigram import NeuralBigramModel, next_character_loss
from novellm.training.neural_demo import run_optimization_demo
from scripts.environment import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    device = select_device(args.device)

    tiny = run_optimization_demo(str(device), steps=args.steps, seed=args.seed)
    print("Tiny cyclic-batch overfit demonstration:")
    print("  device: {}".format(tiny.device))
    print("  vocabulary: {}".format(tiny.vocab_size))
    print("  embedding dimension: {}".format(tiny.embedding_dim))
    print("  parameters: {}".format(tiny.parameter_count))
    print("  initial loss: {:.6f}".format(tiny.initial_loss))
    print("  final loss: {:.6f}".format(tiny.final_loss))
    print("  parameters changed: {}".format(tiny.parameters_changed))
    print("  gradients finite: {}".format(tiny.gradients_finite))
    print("  tiny batch overfit: {}".format(tiny.overfit))

    corpus = load_sample_corpus()
    vocabulary = CharacterVocabulary.from_text(corpus)
    inputs, targets = make_next_character_pairs(corpus, vocabulary)
    inputs = inputs.to(device)
    targets = targets.to(device)
    torch.manual_seed(args.seed)
    model = NeuralBigramModel(vocabulary.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    initial_loss = float(next_character_loss(model(inputs), targets).detach().cpu().item())
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = next_character_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
    final_loss = float(next_character_loss(model(inputs), targets).detach().cpu().item())
    sample = generate_neural_text(
        model,
        vocabulary,
        start_character="h",
        length=200,
        temperature=1.0,
        seed=42,
    )
    print("\nBundled synthetic-corpus experiment:")
    print("  corpus characters: {}".format(len(corpus)))
    print("  vocabulary: {}".format(vocabulary.size))
    print("  transitions: {}".format(inputs.numel()))
    print("  parameters: {}".format(sum(parameter.numel() for parameter in model.parameters())))
    print("  device: {}".format(device))
    print("  initial loss: {:.6f}".format(initial_loss))
    print("  final loss: {:.6f}".format(final_loss))
    print("  generation seed: 42; start: 'h'; length: 200; temperature: 1.0")
    print("  generated sample:\n{}".format(sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
