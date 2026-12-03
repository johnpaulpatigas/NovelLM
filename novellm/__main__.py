"""Command-line interface for the educational NovelLM project."""

import argparse

from novellm.data.corpus import load_sample_corpus
from novellm.data.vocabulary import CharacterVocabulary
from novellm.models.bigram import StatisticalBigramModel


def _fit_sample(smoothing: float) -> tuple[str, StatisticalBigramModel]:
    text = load_sample_corpus()
    return text, StatisticalBigramModel(smoothing=smoothing).fit(text)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="M1 statistical character bigram tools (CPU only)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train-bigram", help="Count transitions in the sample corpus."
    )
    train_parser.add_argument("--smoothing", type=float, default=0.0)

    inspect_parser = subparsers.add_parser(
        "inspect-bigram", help="Inspect one character's transition row."
    )
    inspect_parser.add_argument("--character", required=True)
    inspect_parser.add_argument("--show", choices=("counts", "probabilities"), default="counts")
    inspect_parser.add_argument("--smoothing", type=float, default=0.0)

    generate_parser = subparsers.add_parser(
        "generate-bigram", help="Generate from the sample corpus model."
    )
    generate_parser.add_argument("--start", required=True)
    generate_parser.add_argument("--length", type=int, default=200)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--temperature", type=float, default=1.0)
    generate_parser.add_argument("--smoothing", type=float, default=0.0)

    args = parser.parse_args()
    try:
        text, model = _fit_sample(args.smoothing)
        if args.command == "train-bigram":
            vocabulary = CharacterVocabulary.from_text(text)
            print("Fitted statistical bigram model on sample corpus.")
            print("Corpus characters: {}".format(len(text)))
            print("Vocabulary size: {}".format(vocabulary.size))
            print("Observed transitions: {}".format(model.total_transitions))
            print("Smoothing: {}".format(model.smoothing))
        elif args.command == "inspect-bigram":
            if args.show == "counts":
                values = model.counts_for(args.character)
            else:
                values = model.probabilities_for(args.character)
            assert model.vocabulary is not None
            print("Current character: {!r}".format(args.character))
            print("Next-character {}:".format(args.show))
            for character, value in zip(model.vocabulary.characters, values):
                if value:
                    print("  {!r}: {}".format(character, value))
        else:
            print(
                model.generate(
                    start_character=args.start,
                    length=args.length,
                    seed=args.seed,
                    temperature=args.temperature,
                )
            )
    except (TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
