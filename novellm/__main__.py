"""Command-line interface for the educational NovelLM project."""

import argparse
from dataclasses import replace
from pathlib import Path

from novellm.data.corpus import load_corpus, load_sample_corpus
from novellm.data.splits import prepare_character_data
from novellm.data.vocabulary import CharacterVocabulary
from novellm.evaluation.comparison import (
    run_bigram_comparison,
    summarize_report,
    write_evaluation_report,
)
from novellm.generation.neural_bigram import generate_neural_text
from novellm.models.bigram import StatisticalBigramModel
from novellm.tokenizer import ByteTokenizer
from novellm.training.config import TrainingConfig
from novellm.training.engine import (
    build_neural_bigram_engine,
    load_neural_bigram_checkpoint,
    read_checkpoint,
)


def _fit_sample(smoothing: float) -> tuple[str, StatisticalBigramModel]:
    text = load_sample_corpus()
    return text, StatisticalBigramModel(smoothing=smoothing).fit(text)


def _sample_documents() -> tuple[str, ...]:
    """Keep the bundled sample's paragraph boundaries as document boundaries."""
    return tuple(paragraph for paragraph in load_sample_corpus().split("\n\n") if paragraph)


def _documents_from_path(path: Path) -> tuple[str, ...]:
    """Load any UTF-8 text file and treat blank-line paragraphs as documents."""
    text = load_corpus(path)
    documents = tuple(paragraph for paragraph in text.split("\n\n") if paragraph)
    if not documents:
        raise ValueError("Dataset contains no non-empty text.")
    return documents


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", "--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--scheduler", choices=("cosine", "none"), default="cosine")
    parser.add_argument("--scheduler-steps", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoint-interval", type=int, default=100)


def _config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        validation_interval=args.validation_interval,
        evaluation_batch_count=args.eval_batches,
        seed=args.seed,
        device=args.device,
        scheduler=None if args.scheduler == "none" else args.scheduler,
        scheduler_steps=args.scheduler_steps,
        validation_fraction=args.validation_fraction,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
    )


def _print_tokenizer_summary(tokenizer: ByteTokenizer) -> None:
    print("Tokenizer type: {}".format(tokenizer.tokenizer_type))
    print("Vocabulary size: {}".format(tokenizer.vocab_size))
    print("Base byte vocabulary size: {}".format(tokenizer.base_vocabulary_size))
    print("Special tokens:")
    for special in tokenizer.special_tokens.tokens:
        print("  {} = {}".format(special.token, special.id))
    print("Learned BPE merges: 0 (M2.1 implements byte tokens only)")


def main() -> int:
    parser = argparse.ArgumentParser(description="NovelLM language-model and tokenizer tools.")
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

    prepare_parser = subparsers.add_parser(
        "prepare-data", help="Split the bundled corpus and report pair counts."
    )
    prepare_parser.add_argument("--validation-fraction", type=float, default=0.1)
    prepare_parser.add_argument("--seed", type=int, default=17)

    train_parser = subparsers.add_parser("train", help="Train the neural bigram.")
    _add_training_arguments(train_parser)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a saved neural checkpoint on validation text."
    )
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    evaluate_parser.add_argument("--eval-batches", type=int, default=None)

    resume_parser = subparsers.add_parser(
        "resume", help="Resume neural bigram training from a checkpoint."
    )
    resume_parser.add_argument("--checkpoint", type=Path, required=True)
    resume_parser.add_argument("--steps", type=int, default=500, help="Additional update steps.")
    resume_parser.add_argument("--device", choices=("auto", "cpu", "mps"), default=None)

    neural_generate_parser = subparsers.add_parser(
        "generate", help="Generate text from a saved neural checkpoint."
    )
    neural_generate_parser.add_argument("--checkpoint", type=Path, required=True)
    neural_generate_parser.add_argument("--start", required=True)
    neural_generate_parser.add_argument("--length", type=int, default=200)
    neural_generate_parser.add_argument("--temperature", type=float, default=1.0)
    neural_generate_parser.add_argument("--seed", type=int, default=42)
    neural_generate_parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")

    compare_parser = subparsers.add_parser(
        "compare-bigrams",
        help="Compare the statistical and neural bigrams on one shared split.",
    )
    _add_training_arguments(compare_parser)
    compare_parser.set_defaults(checkpoint_dir=Path("checkpoints/evaluation"))
    compare_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="UTF-8 text file whose blank-line paragraphs are separate documents.",
    )
    compare_parser.add_argument("--smoothing", type=float, default=0.1)
    compare_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Load an existing neural checkpoint instead of training a new model.",
    )
    compare_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report destination; defaults to evaluation/reports/<evaluation-id>.json.",
    )
    compare_parser.add_argument("--generation-start", default="T")
    compare_parser.add_argument("--generation-length", type=int, default=200)
    compare_parser.add_argument("--generation-seed", type=int, default=42)
    compare_parser.add_argument("--temperature", type=float, default=1.0)

    subparsers.add_parser(
        "tokenizer-info",
        help="Report byte vocabulary size, special-token IDs, and merge count.",
    )

    tokenizer_encode_parser = subparsers.add_parser(
        "tokenizer-encode",
        help="Encode one string as UTF-8 byte token IDs.",
    )
    tokenizer_encode_parser.add_argument("text", help="Text to encode exactly as supplied.")

    tokenizer_decode_parser = subparsers.add_parser(
        "tokenizer-decode",
        help="Decode UTF-8 byte token IDs back to text.",
    )
    tokenizer_decode_parser.add_argument("token_ids", nargs="+", type=int)
    tokenizer_decode_parser.add_argument(
        "--include-special",
        action="store_true",
        help="Render reserved special-token IDs instead of rejecting them.",
    )

    args = parser.parse_args()
    try:
        if args.command == "tokenizer-info":
            _print_tokenizer_summary(ByteTokenizer())
        elif args.command == "tokenizer-encode":
            tokenizer = ByteTokenizer()
            encoded = tokenizer.encode(args.text)
            _print_tokenizer_summary(tokenizer)
            print("Text: {!r}".format(args.text))
            print("Encoded token IDs: {}".format(encoded))
            print("Decoded text: {!r}".format(tokenizer.decode(encoded)))
        elif args.command == "tokenizer-decode":
            tokenizer = ByteTokenizer()
            decoded = tokenizer.decode(
                args.token_ids, include_special=args.include_special
            )
            _print_tokenizer_summary(tokenizer)
            print("Token IDs: {}".format(args.token_ids))
            print("Decoded text: {!r}".format(decoded))
        if args.command in ("train-bigram", "inspect-bigram", "generate-bigram"):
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
        elif args.command == "generate-bigram":
            print(
                model.generate(
                    start_character=args.start,
                    length=args.length,
                    seed=args.seed,
                    temperature=args.temperature,
                )
            )
        elif args.command == "prepare-data":
            data = prepare_character_data(
                _sample_documents(),
                validation_fraction=args.validation_fraction,
                seed=args.seed,
            )
            print("Sample corpus characters: {}".format(len(load_sample_corpus())))
            print("Vocabulary size: {}".format(data.vocabulary.size))
            print("Training documents: {}".format(len(data.train_documents)))
            print("Validation documents: {}".format(len(data.validation_documents)))
            print("Training pairs: {}".format(data.train_inputs.numel()))
            print("Validation pairs: {}".format(data.validation_inputs.numel()))
        elif args.command == "train":
            config = _config_from_args(args)
            data = prepare_character_data(
                _sample_documents(), config.validation_fraction, config.seed
            )
            engine = build_neural_bigram_engine(data, config)
            initial_loss = engine.training_loss()
            history = engine.train()
            print("Device: {}".format(engine.device))
            print("Vocabulary: {}".format(data.vocabulary.size))
            print("Training pairs: {}".format(data.train_inputs.numel()))
            print("Validation pairs: {}".format(data.validation_inputs.numel()))
            print("Initial training loss: {:.6f}".format(initial_loss))
            print("Final training loss: {:.6f}".format(engine.training_loss()))
            print("Final validation loss: {:.6f}".format(engine.evaluate()))
            print("Learning rate: {:.8g}".format(engine.optimizer.param_groups[0]["lr"]))
            print("Checkpoint: {}".format(config.checkpoint_dir / "latest.pt"))
            print("Recorded steps: {}".format(len(history)))
        elif args.command in ("evaluate", "resume"):
            payload = read_checkpoint(str(args.checkpoint))
            config = TrainingConfig.from_dict(payload["training_config"])
            if args.command == "resume":
                config = replace(
                    config,
                    steps=args.steps,
                    device=args.device or config.device,
                )
            else:
                config = replace(
                    config,
                    device=args.device,
                    evaluation_batch_count=args.eval_batches
                    if args.eval_batches is not None
                    else config.evaluation_batch_count,
                )
            data = prepare_character_data(
                _sample_documents(), config.validation_fraction, config.seed
            )
            engine = build_neural_bigram_engine(data, config)
            engine.load_checkpoint(str(args.checkpoint))
            if args.command == "evaluate":
                print("Validation loss: {:.6f}".format(engine.evaluate()))
                evaluation_limit = config.evaluation_batch_count
                evaluated_examples = data.validation_inputs.numel()
                if evaluation_limit is not None:
                    evaluated_examples = min(
                        evaluated_examples, evaluation_limit * config.batch_size
                    )
                print("Validation examples evaluated: {}".format(evaluated_examples))
            else:
                initial_step = engine.global_step
                history = engine.train(steps=args.steps)
                print("Resumed from step {} to step {}.".format(initial_step, engine.global_step))
                print("Final training loss: {:.6f}".format(engine.training_loss()))
                print("Final validation loss: {:.6f}".format(engine.evaluate()))
                print("Checkpoint: {}".format(config.checkpoint_dir / "latest.pt"))
                print("Additional recorded steps: {}".format(len(history)))
        elif args.command == "compare-bigrams":
            config = _config_from_args(args)
            documents = (
                _sample_documents() if args.dataset is None else _documents_from_path(args.dataset)
            )
            report = run_bigram_comparison(
                documents,
                config,
                smoothing=args.smoothing,
                dataset_path=args.dataset,
                checkpoint_path=args.checkpoint,
                generation_start=args.generation_start,
                generation_length=args.generation_length,
                generation_seed=args.generation_seed,
                generation_temperature=args.temperature,
            )
            report_path = args.report or (
                Path("evaluation") / "reports" / "{}.json".format(report["evaluation_id"])
            )
            write_evaluation_report(report, report_path)
            print(summarize_report(report))
            print("Device: {}".format(report["hardware"]["selected_device"]))
            print("Statistical sample:\n{}".format(report["generation"]["statistical_bigram"]["text"]))
            print("Neural sample:\n{}".format(report["generation"]["neural_bigram"]["text"]))
            print("Report: {}".format(report_path))
        elif args.command == "generate":
            neural_model, vocabulary, _ = load_neural_bigram_checkpoint(
                str(args.checkpoint), device=args.device
            )
            print(
                generate_neural_text(
                    neural_model,
                    vocabulary,
                    start_character=args.start,
                    length=args.length,
                    temperature=args.temperature,
                    seed=args.seed,
                )
            )
    except (OSError, TypeError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
