"""Command-line interface for the educational NovelLM project."""

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

from novellm.data.corpus import load_corpus, load_sample_corpus
from novellm.data.splits import prepare_character_data
from novellm.data.vocabulary import CharacterVocabulary
from novellm.dataset import (
    batch_count,
    default_dataset_dir,
    format_dataset_summary,
    load_prepared_dataset,
    prepare_and_save_dataset,
    validate_prepared_dataset,
)
from novellm.corpus import (
    STATISTICS_REPORT_FILENAME,
    VALIDATION_REPORT_FILENAME,
    default_corpus_dir,
    inspect_corpus,
    load_manifest,
    process_corpus,
    run_statistics,
    run_validation,
    write_report,
)
from novellm.corpus.io import write_json_atomic
from novellm.corpus.models import count_severity
from novellm.evaluation.comparison import (
    run_bigram_comparison,
    summarize_report,
    write_evaluation_report,
)
from novellm.generation.neural_bigram import generate_neural_text
from novellm.models.bigram import StatisticalBigramModel
from novellm.tokenizer import (
    BPETokenizer,
    ByteTokenizer,
    compare_tokenizers,
    load_corpus_paragraphs,
    load_tokenizer,
    save_tokenizer,
    train_bpe_from_corpus,
)
from novellm.training.config import TrainingConfig
from novellm.training.engine import (
    build_neural_bigram_engine,
    load_neural_bigram_checkpoint,
    read_checkpoint,
)
from novellm.generation import (
    GenerationConfig,
    GenerationResult,
    generate_text,
    load_model_for_generation,
)
from novellm.generation.literary_benchmark import benchmark_literary_generation
from novellm.training.checkpoint import (
    checkpoint_metadata_summary,
    metadata_json,
    read_transformer_checkpoint,
)
from novellm.training.transformer_config import TransformerTrainingConfig
from novellm.training.mps_profile import (
    apply_mps_runtime_optimizations,
    mps_available,
    mps_training_profile,
)
from novellm.model import TransformerConfig
from novellm.training.transformer_engine import (
    build_transformer_engine,
    load_transformer_engine,
    safe_perplexity,
    transformer_model_config,
)
from scripts.environment import select_device
from novellm.tokenizer.benchmark import run_long_input_benchmarks
from novellm.tokenizer.heldout import (
    load_books_for_heldout,
    run_leave_one_book_out_evaluation,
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


def _print_tokenizer_summary(tokenizer: object) -> None:
    print("Tokenizer type: {}".format(tokenizer.tokenizer_type))
    print("Vocabulary size: {}".format(tokenizer.vocab_size))
    print("Base byte vocabulary size: {}".format(tokenizer.base_vocabulary_size))
    print("Special tokens:")
    for special in tokenizer.special_tokens.tokens:
        print("  {} = {}".format(special.token, special.id))
    if isinstance(tokenizer, BPETokenizer):
        print("Learned BPE merges: {}".format(len(tokenizer.merges)))
    else:
        print("Learned BPE merges: 0 (M2.1 implements byte tokens only)")


def _add_corpus_directory_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="External corpus workspace; defaults to ~/Developer/NovelLM-Corpus.",
    )


def _print_corpus_inspection(report: dict) -> None:
    print("Raw EPUB files: {}".format(report["raw_file_count"]))
    for book in report["books"]:
        if book.get("status") == "error":
            print("  {}: ERROR {}".format(book.get("filename"), book.get("error")))
            continue
        metadata = book.get("metadata", {})
        authors = ", ".join(metadata.get("authors", [])) or "unknown author"
        print(
            "  {}: {!r} by {} (EPUB {}, {} spine documents, {} TOC entries, {} bytes)".format(
                book.get("filename"),
                metadata.get("title"),
                authors,
                book.get("epub_version"),
                book.get("spine_document_count"),
                book.get("toc_entry_count"),
                book.get("size_bytes"),
            )
        )
        print("    sha256: {}".format(book.get("sha256")))
        for issue in book.get("issues", []):
            print("    {} [{}] {}".format(issue["severity"], issue["code"], issue["message"]))


def _print_extraction_result(result: dict, manifest: dict) -> None:
    entries = {entry.get("book_id"): entry for entry in manifest.get("books", [])}
    for outcome in result["outcomes"]:
        status = outcome["status"]
        if status == "failed":
            print("FAILED {}: {}".format(outcome.get("source"), outcome.get("error")))
            continue
        entry = entries.get(outcome.get("book_id"), {})
        print(
            "{} {}: {!r} — {} chapters, {} paragraphs, {} words".format(
                status.upper(),
                outcome.get("book_id"),
                entry.get("title"),
                entry.get("chapter_count"),
                entry.get("paragraph_count"),
                entry.get("word_count"),
            )
        )
        if entry.get("extraction_status"):
            print(
                "  extraction: {}; validation: {}".format(
                    entry.get("extraction_status"), entry.get("validation_status")
                )
            )
        print("  processed: {}".format(entry.get("processed_filename")))
    print(
        "Processed: {}; skipped: {}; failed: {}".format(
            result["processed_count"], result["skipped_count"], result["failed_count"]
        )
    )
    print("Manifest: {}".format(result["manifest_path"]))


def _print_validation_report(report: dict) -> None:
    print("Validation status: {}".format(report["status"]))
    print(
        "Issues: {} errors, {} warnings, {} informational".format(
            report["issue_counts"]["error"],
            report["issue_counts"]["warning"],
            report["issue_counts"]["info"],
        )
    )
    for book in report["books"]:
        print(
            "{}: {} ({})".format(
                book.get("book_id"), book.get("status"), book.get("title")
            )
        )
        print(
            "  source hash matches: {}; manifest consistent: {}".format(
                book.get("source_hash_matches"), book.get("manifest_consistent")
            )
        )
        for issue in book.get("issues", []):
            location = " at {}".format(issue["location"]) if issue.get("location") else ""
            print(
                "  {} [{}] {}{}".format(
                    issue["severity"], issue["code"], issue["message"], location
                )
            )
    for issue in report.get("manifest_issues", []):
        location = " at {}".format(issue["location"]) if issue.get("location") else ""
        print(
            "manifest {} [{}] {}{}".format(
                issue["severity"], issue["code"], issue["message"], location
            )
        )


def _print_corpus_statistics(report: dict) -> None:
    statistics = report["statistics"]
    print("Books: {}".format(statistics["book_count"]))
    print("Chapters: {}".format(statistics["chapter_count"]))
    print("Paragraphs: {}".format(statistics["paragraph_count"]))
    print("Words: {}".format(statistics["word_count"]))
    print("Characters: {}".format(statistics["character_count"]))
    print("Non-whitespace characters: {}".format(statistics["non_whitespace_character_count"]))
    print("Vocabulary size: {}".format(statistics["vocabulary_size"]))
    for book in statistics.get("books", []):
        print(
            "  {}: {} chapters, {} paragraphs, {} words, {} vocabulary".format(
                book.get("title"),
                book.get("chapter_count"),
                book.get("paragraph_count"),
                book.get("word_count"),
                book.get("vocabulary_size"),
            )
        )
    print("Most frequent words:")
    for item in statistics.get("most_frequent_words", [])[:10]:
        print("  {!r}: {}".format(item["value"], item["count"]))


def _corpus_directory(args: argparse.Namespace) -> Path:
    return args.corpus_dir if args.corpus_dir is not None else default_corpus_dir()


def _dataset_tokenizer_path(args: argparse.Namespace, corpus_root: Path) -> Path:
    if getattr(args, "tokenizer", None) is not None:
        return Path(args.tokenizer).expanduser()
    return corpus_root / "tokenizers" / "bpe-2048.json"


def _dataset_directory(args: argparse.Namespace, corpus_root: Path) -> Path:
    if getattr(args, "dataset_dir", None) is not None:
        return Path(args.dataset_dir).expanduser()
    tokenizer_path = _dataset_tokenizer_path(args, corpus_root)
    return default_dataset_dir(corpus_root, tokenizer_path.stem)


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    _add_corpus_directory_argument(parser)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Tokenizer artifact path (defaults to <corpus-dir>/tokenizers/bpe-2048.json).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Dataset artifact directory (defaults to <corpus-dir>/datasets/<tokenizer-name>).",
    )


def _add_transformer_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Prepared M3.1 dataset directory; required, with no synthetic fallback.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Tokenizer artifact used by the dataset; required and hash-verified.",
    )


def _add_transformer_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument(
        "--lr-decay", choices=("cosine", "constant"), default="cosine"
    )
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("checkpoints/transformer")
    )
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--logging-interval", type=int, default=1)
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="JSONL metrics destination; defaults to <checkpoint-dir>/training.jsonl.",
    )
    parser.add_argument("--validation-batch-limit", type=int, default=None)
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Stop after this many optimizer updates and save a resumable checkpoint.",
    )


def _add_mps_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mps-optimize",
        action="store_true",
        help="On Apple MPS, probe GPU memory and use a larger micro-batch "
        "(same effective batch by default).",
    )
    parser.add_argument(
        "--effective-batch-size",
        type=int,
        default=112,
        help="Target windows per optimizer update when --mps-optimize is set.",
    )


def _apply_mps_optimize_args(
    args: argparse.Namespace,
    dataset: object,
    *,
    checkpoint_path: Path | None = None,
) -> None:
    requested = args.device if getattr(args, "device", None) is not None else "auto"
    if getattr(args, "mps_optimize", False):
        if not mps_available():
            raise SystemExit("--mps-optimize requires PyTorch MPS.")
        if checkpoint_path is not None:
            payload = read_transformer_checkpoint(checkpoint_path)
            model_config = TransformerConfig(**dict(payload["model_config"]))
        else:
            model_config = _transformer_model_config_from_args(args, dataset)
        profile = mps_training_profile(
            dataset,
            model_config,
            effective_batch_target=args.effective_batch_size,
        )
        args.batch_size = profile["batch_size"]
        args.gradient_accumulation_steps = profile["gradient_accumulation_steps"]
        print(
            "MPS optimize: micro-batch={}, accumulation={}, effective={}, "
            "~{} micro-batches/epoch (probed max {}).".format(
                profile["batch_size"],
                profile["gradient_accumulation_steps"],
                profile["effective_batch_size"],
                profile["micro_batches_per_epoch"],
                profile["probed_max_micro_batch"],
            ),
            file=sys.stderr,
        )
    elif select_device(requested).type == "mps":
        apply_mps_runtime_optimizations()


def _add_transformer_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--layer-norm-eps", type=float, default=None)


def _add_transformer_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional override for the checkpoint directory restored from the checkpoint.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Optional JSONL log destination for the resumed run.",
    )


def _transformer_training_config_from_args(
    args: argparse.Namespace,
) -> TransformerTrainingConfig:
    log_path = args.log_path
    if log_path is None:
        log_path = Path(args.checkpoint_dir) / "training.jsonl"
    return TransformerTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        gradient_clip_norm=args.gradient_clip_norm,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        lr_decay=args.lr_decay,
        min_lr_ratio=args.min_lr_ratio,
        seed=args.seed,
        device=args.device,
        deterministic=args.deterministic,
        checkpoint_interval=args.checkpoint_interval,
        logging_interval=args.logging_interval,
        checkpoint_dir=args.checkpoint_dir,
        log_path=log_path,
        validation_batch_limit=args.validation_batch_limit,
    )


def _transformer_model_config_from_args(
    args: argparse.Namespace, dataset: object
):
    overrides = {}
    for argument, field in (
        ("d_model", "d_model"),
        ("n_heads", "n_heads"),
        ("d_ff", "d_ff"),
        ("n_layers", "n_layers"),
        ("dropout", "dropout"),
        ("layer_norm_eps", "layer_norm_eps"),
    ):
        value = getattr(args, argument, None)
        if value is not None:
            overrides[field] = value
    return transformer_model_config(dataset, **overrides)


def _load_transformer_dataset(args: argparse.Namespace):
    return load_prepared_dataset(
        Path(args.dataset_dir).expanduser(),
        verify_tokenizer=True,
        tokenizer_path=Path(args.tokenizer).expanduser(),
    )


def _print_transformer_run_summary(engine, records: list) -> None:
    print("Device: {}".format(engine.device))
    print(
        "Dataset: {} training sequences, {} validation sequences".format(
            engine.dataset.train.sequence_count,
            engine.dataset.validation.sequence_count,
        )
    )
    print(
        "Model: d_model={}, n_heads={}, d_ff={}, n_layers={}, parameters={}".format(
            engine.model.config.d_model,
            engine.model.config.n_heads,
            engine.model.config.d_ff,
            engine.model.config.n_layers,
            engine.model.parameter_summary()["trainable_parameters"],
        )
    )
    print(
        "Batching: micro-batch={}, accumulation={}, effective batch={}".format(
            engine.config.batch_size,
            engine.config.gradient_accumulation_steps,
            engine.config.effective_batch_size,
        )
    )
    print(
        "Schedule: {} micro-batches/epoch, {} optimizer updates/epoch, {} total updates".format(
            engine.micro_batches_per_epoch,
            engine.updates_per_epoch,
            engine.total_optimizer_steps,
        )
    )
    print(
        "Progress: epoch {}/{}, optimizer updates {}/{}, target tokens seen {}".format(
            engine.epoch,
            engine.config.epochs,
            engine.optimizer_updates,
            engine.total_optimizer_steps,
            engine.progress["tokens_seen"],
        )
    )
    best = engine.progress["best_validation_loss"]
    if best is not None:
        print("Best validation loss: {:.6f}".format(best))
    final_records = [record for record in records if record["event"] == "epoch"]
    if final_records:
        latest = final_records[-1]
        print("Final epoch train loss: {:.6f}".format(latest["train_loss"]))
        print(
            "Final validation loss: {:.6f} (perplexity {:.6f})".format(
                latest["validation_loss"], latest["validation_perplexity"]
            )
        )
    print("Checkpoint: {}".format(Path(engine.config.checkpoint_dir) / "latest.pt"))
    if engine.config.log_path is not None:
        print("Metrics log: {}".format(engine.config.log_path))
    if not engine.finished:
        print(
            "Stopped before completion; resume with 'transformer resume' and the saved checkpoint."
        )


def _run_transformer_training(args: argparse.Namespace, *, resume: bool) -> None:
    dataset = _load_transformer_dataset(args)
    if resume:
        _apply_mps_optimize_args(args, dataset, checkpoint_path=args.checkpoint)
        overrides = {}
        if args.checkpoint_dir is not None:
            overrides["checkpoint_dir"] = args.checkpoint_dir
        if args.log_path is not None:
            overrides["log_path"] = args.log_path
        if getattr(args, "epochs", None) is not None:
            overrides["epochs"] = args.epochs
        if getattr(args, "mps_optimize", False):
            overrides["batch_size"] = args.batch_size
            overrides["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        engine = load_transformer_engine(
            args.checkpoint,
            dataset,
            device=args.device,
            config_overrides=overrides,
        )
        if engine.finished:
            payload = read_transformer_checkpoint(args.checkpoint)
            saved_epochs = int(payload["training_config"]["epochs"])
            raise SystemExit(
                "Checkpoint already completed {} epochs. Pass a larger --epochs "
                "value to continue (for example --epochs {}).".format(
                    saved_epochs, saved_epochs + 10
                )
            )
    else:
        _apply_mps_optimize_args(args, dataset)
        config = _transformer_training_config_from_args(args)
        model_config = _transformer_model_config_from_args(args, dataset)
        engine = build_transformer_engine(dataset, config, model_config=model_config)

    records = engine.train(max_updates=args.max_updates)
    _print_transformer_run_summary(engine, records)


def _run_transformer_evaluate(args: argparse.Namespace) -> None:
    dataset = _load_transformer_dataset(args)
    overrides = {}
    if args.validation_batch_limit is not None:
        overrides["validation_batch_limit"] = args.validation_batch_limit
    engine = load_transformer_engine(
        args.checkpoint,
        dataset,
        device=args.device,
        config_overrides=overrides,
    )
    result = engine.evaluate()
    print("Device: {}".format(engine.device))
    print("Checkpoint: {}".format(args.checkpoint))
    print("Validation loss: {:.6f}".format(result["loss"]))
    print("Validation perplexity: {:.6f}".format(result["perplexity"]))
    print("Valid target tokens: {}".format(result["valid_target_tokens"]))
    print("Validation micro-batches: {}".format(result["batches"]))
    print("Validation duration seconds: {:.6f}".format(result["duration_seconds"]))


def _run_transformer_probe_mps(args: argparse.Namespace) -> None:
    dataset = _load_transformer_dataset(args)
    if not mps_available():
        raise SystemExit("MPS is not available in this PyTorch runtime.")
    if args.checkpoint is not None:
        payload = read_transformer_checkpoint(args.checkpoint.expanduser())
        model_config = TransformerConfig(**dict(payload["model_config"]))
    else:
        model_config = _transformer_model_config_from_args(args, dataset)
    profile = mps_training_profile(
        dataset,
        model_config,
        effective_batch_target=args.effective_batch_size,
    )
    train_command = (
        "python -m novellm transformer train --dataset-dir {dataset} "
        "--tokenizer {tokenizer} --device mps --mps-optimize "
        "--effective-batch-size {effective}"
    ).format(
        dataset=Path(args.dataset_dir).expanduser(),
        tokenizer=Path(args.tokenizer).expanduser(),
        effective=args.effective_batch_size,
    )
    print(
        json.dumps(
            {"profile": profile, "example_train_command": train_command},
            indent=2,
            sort_keys=True,
        )
    )


def _run_transformer_inspect_config(args: argparse.Namespace) -> None:
    dataset = _load_transformer_dataset(args)
    _apply_mps_optimize_args(args, dataset)
    config = _transformer_training_config_from_args(args)
    model_config = _transformer_model_config_from_args(args, dataset)
    micro_batches = batch_count(dataset.train.sequence_count, config.batch_size)
    updates_per_epoch = (
        micro_batches + config.gradient_accumulation_steps - 1
    ) // config.gradient_accumulation_steps
    total_updates = config.epochs * updates_per_epoch
    config.validate_schedule_bounds(total_updates)
    payload = {
        "dataset": {
            "train_sequences": dataset.train.sequence_count,
            "validation_sequences": dataset.validation.sequence_count,
            "train_tokens": dataset.train.token_count,
            "validation_tokens": dataset.validation.token_count,
            "context_length": dataset.config.context_length,
            "tokenizer_id": dataset.tokenizer.identifier,
            "tokenizer_sha256": dataset.tokenizer.sha256,
        },
        "model_config": model_config.to_dict(),
        "training_config": config.to_dict(),
        "schedule": {
            "micro_batches_per_epoch": micro_batches,
            "optimizer_updates_per_epoch": updates_per_epoch,
            "total_optimizer_updates": total_updates,
            "effective_batch_size": config.effective_batch_size,
            "device": config.device,
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


def _run_transformer_inspect_checkpoint(args: argparse.Namespace) -> None:
    payload = read_transformer_checkpoint(args.checkpoint)
    print(metadata_json(payload))


def _apply_literary_sampling_flag(args: argparse.Namespace) -> None:
    """Apply M3.6 literary sampling defaults when ``--literary-sampling`` is set."""
    if not getattr(args, "literary_sampling", False):
        return
    args.top_p = 0.92
    args.repetition_penalty = 1.12
    if args.top_k == 0:
        args.top_k = 40
    if getattr(args, "no_repeat_ngram_size", 0) == 0:
        args.no_repeat_ngram_size = 3
    if getattr(args, "min_new_tokens", 0) == 0:
        args.min_new_tokens = min(8, getattr(args, "max_new_tokens", 8))


def _generation_config_from_args(args: argparse.Namespace) -> GenerationConfig:
    _apply_literary_sampling_flag(args)
    return GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        greedy=args.greedy,
        stop_on_eos=not args.no_stop_on_eos,
        min_new_tokens=args.min_new_tokens,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        mask_invalid_utf8_bytes=not args.no_utf8_byte_mask,
    )


def _checkpoint_finished_training(payload: dict) -> bool:
    progress = payload.get("progress")
    training = payload.get("training_config")
    if not isinstance(progress, dict) or not isinstance(training, dict):
        return False
    epoch = progress.get("epoch")
    configured = training.get("epochs")
    batches = progress.get("batches_in_epoch")
    if not isinstance(epoch, int) or not isinstance(configured, int):
        return False
    if batches not in (0, None):
        return False
    return epoch >= configured


def _stderr_generation_summary(
    payload: dict,
    result: GenerationResult,
    config: GenerationConfig,
    *,
    quiet: bool,
) -> None:
    """Print checkpoint and run metadata to stderr (stdout stays plain text)."""
    if quiet:
        return
    progress = payload.get("progress")
    if isinstance(progress, dict):
        best_val = progress.get("best_validation_loss")
        if isinstance(best_val, (int, float)) and math.isfinite(float(best_val)):
            val = float(best_val)
            ppl = safe_perplexity(val)
            print(
                "# checkpoint best validation loss {:.4f} (perplexity {:.1f})".format(
                    val, ppl
                ),
                file=sys.stderr,
            )
            if val > 4.5:
                if config.top_p >= 1.0 and config.repetition_penalty <= 1.0:
                    print(
                        "# hint: val loss above ~4.5 usually means incoherent prose; "
                        "train longer and/or pass --literary-sampling "
                        "(or --literary-sampling / --top-p 0.92 --repetition-penalty 1.12 "
                        "--top-k 40 --no-repeat-ngram-size 3 --min-new-tokens 8)",
                        file=sys.stderr,
                    )
                elif _checkpoint_finished_training(payload):
                    print(
                        "# hint: validation loss {:.2f} is still high and this run "
                        "finished all configured epochs; extend training, e.g.\n"
                        "#   python -m novellm transformer resume --checkpoint <best.pt> "
                        "--dataset-dir <dataset> --tokenizer <tokenizer.json> "
                        "--epochs 20 --device mps".format(val),
                        file=sys.stderr,
                    )
                else:
                    print(
                        "# hint: validation loss {:.2f} is still high; expect weak "
                        "continuations until training pushes val loss toward ~3–4".format(
                            val
                        ),
                        file=sys.stderr,
                    )
    print(
        "# generated {} tokens, stopped_on_eos={}, prompt_truncated={}, device={}".format(
            result.generated_token_count,
            result.stopped_on_eos,
            result.prompt_truncated,
            result.device,
        ),
        file=sys.stderr,
    )


def _run_transformer_generate(args: argparse.Namespace) -> None:
    if args.prompt is not None:
        prompt = args.prompt
    else:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")

    tokenizer = load_tokenizer(args.tokenizer)
    model, payload = load_model_for_generation(
        args.checkpoint,
        tokenizer=tokenizer,
        tokenizer_path=args.tokenizer,
        device=args.device,
    )
    config = _generation_config_from_args(args)
    result = generate_text(model, tokenizer, prompt, config)
    _stderr_generation_summary(payload, result, config, quiet=args.quiet)
    displayed_text = (
        result.generated_text if args.continuation_only else result.text
    )
    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(displayed_text, encoding="utf-8")
        print(
            "Saved {} generated tokens to {} (device={}).".format(
                result.generated_token_count, output_path, result.device
            )
        )
    else:
        print(displayed_text)


def _run_transformer_benchmark_generation(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.tokenizer)
    model, payload = load_model_for_generation(
        args.checkpoint,
        tokenizer=tokenizer,
        tokenizer_path=args.tokenizer,
        device=args.device,
    )
    config = _generation_config_from_args(args)
    report = benchmark_literary_generation(model, tokenizer, config)
    payload_meta = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "best_validation_loss": payload.get("progress", {}).get(
            "best_validation_loss"
        ),
        "epoch": payload.get("progress", {}).get("epoch"),
    }
    output = {"checkpoint_metadata": payload_meta, **report.to_dict()}
    text = json.dumps(output, indent=2, sort_keys=True)
    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print("Wrote literary benchmark report to {}.".format(output_path))
    else:
        print(text)


def _print_dataset_validation(report: dict) -> None:
    for check in report["checks"]:
        print(
            "  [{}] {}: {}".format(
                str(check["status"]).upper(), check["name"], check["message"]
            )
        )
    print("Checks: {}".format(report["check_count"]))
    if report["warnings"]:
        print("Warnings: {}".format(len(report["warnings"])))
    if report["errors"]:
        print("Errors: {}".format(len(report["errors"])))
    print("Status: {}".format(str(report["status"]).upper()))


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

    tokenizer_train_bpe = subparsers.add_parser(
        "tokenizer-train-bpe",
        help="Train a byte-level BPE tokenizer from the processed corpus.",
    )
    _add_corpus_directory_argument(tokenizer_train_bpe)
    tokenizer_train_bpe.add_argument(
        "--vocab-size",
        type=int,
        default=512,
        help="Target vocabulary size (must be >= 260).",
    )
    tokenizer_train_bpe.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency required to learn a merge.",
    )
    tokenizer_train_bpe.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output tokenizer JSON path (defaults to <corpus-dir>/tokenizers/bpe-<vocab-size>.json).",
    )
    tokenizer_train_bpe.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output training report JSON path (defaults to <corpus-dir>/reports/bpe-<vocab-size>.json).",
    )
    tokenizer_train_bpe.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing tokenizer or report file.",
    )

    tokenizer_eval_bpe = subparsers.add_parser(
        "tokenizer-evaluate-bpe",
        help="Compare byte-level tokenization against trained BPE tokenizers.",
    )
    _add_corpus_directory_argument(tokenizer_eval_bpe)
    tokenizer_eval_bpe.add_argument(
        "--tokenizers",
        type=Path,
        nargs="*",
        default=None,
        help="Paths to trained BPE tokenizer JSON files (defaults to <corpus-dir>/tokenizers/bpe-*.json).",
    )
    tokenizer_eval_bpe.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output comparison report JSON path (defaults to <corpus-dir>/reports/tokenizer-comparison.json).",
    )

    tokenizer_heldout_parser = subparsers.add_parser(
        "tokenizer-evaluate-heldout",
        help="Run leave-one-book-out held-out BPE evaluation across all processed books.",
    )
    _add_corpus_directory_argument(tokenizer_heldout_parser)
    tokenizer_heldout_parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Output report directory (defaults to <corpus-dir>/reports/m2.4).",
    )
    tokenizer_heldout_parser.add_argument(
        "--vocab-sizes",
        type=int,
        nargs="+",
        default=[2048, 4096],
        help="Target vocabulary sizes to train and evaluate.",
    )
    tokenizer_heldout_parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency for BPE merge learning.",
    )
    tokenizer_heldout_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing M2.4 report files.",
    )

    tokenizer_bench_parser = subparsers.add_parser(
        "tokenizer-benchmark",
        help="Run long-input performance benchmarks on tokenizers.",
    )
    _add_corpus_directory_argument(tokenizer_bench_parser)
    tokenizer_bench_parser.add_argument(
        "--tokenizers",
        type=Path,
        nargs="*",
        default=None,
        help="Paths to trained BPE tokenizer JSON files (defaults to <corpus-dir>/tokenizers/bpe-*.json).",
    )
    tokenizer_bench_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output benchmark JSON path (defaults to <corpus-dir>/reports/m2.4/long-input-benchmark.json).",
    )
    tokenizer_bench_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing benchmark report file.",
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

    corpus_parser = subparsers.add_parser(
        "corpus",
        help="Inspect, extract, validate, and summarize the external EPUB corpus.",
    )
    corpus_subparsers = corpus_parser.add_subparsers(
        dest="corpus_command", required=True
    )
    corpus_inspect_parser = corpus_subparsers.add_parser(
        "inspect", help="Inspect raw EPUB metadata and structure without extraction."
    )
    _add_corpus_directory_argument(corpus_inspect_parser)
    corpus_extract_parser = corpus_subparsers.add_parser(
        "extract", help="Extract raw EPUBs into structured processed books."
    )
    _add_corpus_directory_argument(corpus_extract_parser)
    corpus_extract_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite processed books whose source hash changed.",
    )
    corpus_extract_parser.add_argument(
        "--rights-declaration",
        default=None,
        help="Provenance statement stored with each processed book.",
    )
    corpus_validate_parser = corpus_subparsers.add_parser(
        "validate", help="Validate processed books, source hashes, and manifest."
    )
    _add_corpus_directory_argument(corpus_validate_parser)
    corpus_stats_parser = corpus_subparsers.add_parser(
        "stats", help="Compute reproducible corpus and per-book statistics."
    )
    _add_corpus_directory_argument(corpus_stats_parser)
    corpus_list_parser = corpus_subparsers.add_parser(
        "list", help="List books recorded in the corpus manifest."
    )
    _add_corpus_directory_argument(corpus_list_parser)

    dataset_prepare_parser = subparsers.add_parser(
        "prepare-dataset",
        help="Tokenize the processed corpus into a deterministic causal dataset.",
    )
    _add_dataset_arguments(dataset_prepare_parser)
    dataset_prepare_parser.add_argument(
        "--context-length",
        type=int,
        default=128,
        help="Causal context length; each stored window has context-length + 1 tokens.",
    )
    dataset_prepare_parser.add_argument(
        "--split-strategy",
        choices=("chapter", "book"),
        default="chapter",
        help="Assign whole chapters (default) or whole books to train/validation.",
    )
    dataset_prepare_parser.add_argument("--validation-fraction", type=float, default=0.1)
    dataset_prepare_parser.add_argument("--seed", type=int, default=17)
    dataset_prepare_parser.add_argument(
        "--packing-scope",
        choices=("paragraph", "chapter"),
        default="paragraph",
        help="Pack disjoint windows within each paragraph (default) or chapter.",
    )
    dataset_prepare_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing non-empty dataset directory.",
    )

    dataset_inspect_parser = subparsers.add_parser(
        "inspect-dataset",
        help="Summarize a prepared token dataset without printing novel text.",
    )
    _add_dataset_arguments(dataset_inspect_parser)

    dataset_validate_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate dataset artifacts, provenance hashes, and split leakage.",
    )
    _add_dataset_arguments(dataset_validate_parser)
    dataset_validate_parser.add_argument(
        "--skip-corpus",
        action="store_true",
        help="Validate artifacts and tokenizer hashes without reloading the corpus.",
    )

    transformer_parser = subparsers.add_parser(
        "transformer", help="Train, resume, evaluate, or inspect the M3.3 Transformer."
    )
    transformer_subparsers = transformer_parser.add_subparsers(
        dest="transformer_command", required=True
    )

    transformer_train_parser = transformer_subparsers.add_parser(
        "train", help="Train a Transformer on an explicit prepared dataset."
    )
    _add_transformer_dataset_arguments(transformer_train_parser)
    _add_transformer_training_arguments(transformer_train_parser)
    _add_mps_training_arguments(transformer_train_parser)
    _add_transformer_model_arguments(transformer_train_parser)

    transformer_resume_parser = transformer_subparsers.add_parser(
        "resume", help="Resume Transformer training from a validated checkpoint."
    )
    _add_transformer_dataset_arguments(transformer_resume_parser)
    _add_mps_training_arguments(transformer_resume_parser)
    transformer_resume_parser.add_argument("--checkpoint", type=Path, required=True)
    transformer_resume_parser.add_argument(
        "--device", choices=("auto", "cpu", "mps"), default=None
    )
    transformer_resume_parser.add_argument("--max-updates", type=int, default=None)
    transformer_resume_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Total epoch count for this run; must exceed the checkpoint when "
        "continuing after a finished run.",
    )
    _add_transformer_output_arguments(transformer_resume_parser)

    transformer_evaluate_parser = transformer_subparsers.add_parser(
        "evaluate", help="Evaluate a Transformer checkpoint on its validation split."
    )
    _add_transformer_dataset_arguments(transformer_evaluate_parser)
    transformer_evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    transformer_evaluate_parser.add_argument(
        "--device", choices=("auto", "cpu", "mps"), default=None
    )
    transformer_evaluate_parser.add_argument(
        "--validation-batch-limit", type=int, default=None
    )

    transformer_inspect_config_parser = transformer_subparsers.add_parser(
        "inspect-config",
        help="Print the resolved model, data, and training configuration without training.",
    )
    _add_transformer_dataset_arguments(transformer_inspect_config_parser)
    _add_transformer_training_arguments(transformer_inspect_config_parser)
    _add_mps_training_arguments(transformer_inspect_config_parser)
    _add_transformer_model_arguments(transformer_inspect_config_parser)

    transformer_probe_mps_parser = transformer_subparsers.add_parser(
        "probe-mps",
        help="Probe Apple MPS and print recommended training batch settings.",
    )
    _add_transformer_dataset_arguments(transformer_probe_mps_parser)
    transformer_probe_mps_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint; model shape is taken from it when set.",
    )
    _add_transformer_model_arguments(transformer_probe_mps_parser)
    transformer_probe_mps_parser.add_argument(
        "--effective-batch-size",
        type=int,
        default=112,
        help="Target windows per optimizer update.",
    )

    transformer_inspect_checkpoint_parser = transformer_subparsers.add_parser(
        "inspect-checkpoint",
        help="Print checkpoint metadata without loading model tensors or novel text.",
    )
    transformer_inspect_checkpoint_parser.add_argument(
        "--checkpoint", type=Path, required=True
    )

    transformer_generate_parser = transformer_subparsers.add_parser(
        "generate",
        help="Generate text autoregressively from a trained Transformer checkpoint.",
    )
    transformer_generate_parser.add_argument(
        "--checkpoint", type=Path, required=True
    )
    transformer_generate_parser.add_argument(
        "--tokenizer", type=Path, required=True
    )
    prompt_group = transformer_generate_parser.add_mutually_exclusive_group(
        required=True
    )
    prompt_group.add_argument("--prompt", type=str, default=None)
    prompt_group.add_argument("--prompt-file", type=Path, default=None)
    transformer_generate_parser.add_argument(
        "--max-new-tokens", type=int, default=128
    )
    transformer_generate_parser.add_argument(
        "--temperature", type=float, default=1.0
    )
    transformer_generate_parser.add_argument("--top-k", type=int, default=0)
    transformer_generate_parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling cutoff in (0, 1]; 1.0 disables top-p.",
    )
    transformer_generate_parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Penalize tokens already in context; 1.0 disables.",
    )
    transformer_generate_parser.add_argument("--seed", type=int, default=None)
    transformer_generate_parser.add_argument(
        "--greedy", action="store_true", default=False
    )
    transformer_generate_parser.add_argument(
        "--no-stop-on-eos", action="store_true", default=False
    )
    transformer_generate_parser.add_argument(
        "--device", choices=("auto", "cpu", "mps"), default="auto"
    )
    transformer_generate_parser.add_argument(
        "--output", type=Path, default=None
    )
    transformer_generate_parser.add_argument(
        "--continuation-only",
        action="store_true",
        default=False,
        help="Print or save only the generated continuation, not the prompt.",
    )
    transformer_generate_parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Do not print checkpoint and generation metadata on stderr.",
    )
    transformer_generate_parser.add_argument(
        "--literary-sampling",
        action="store_true",
        default=False,
        help=(
            "Literary defaults: top-k 40 (if unset), top-p 0.92, repetition-penalty "
            "1.12, no-repeat 3-gram (if unset), min 8 new tokens before EOS (if unset)."
        ),
    )
    transformer_generate_parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=0,
        help="Do not stop on EOS until at least this many tokens are generated.",
    )
    transformer_generate_parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="Ban repeating n-grams of this size; 0 disables.",
    )
    transformer_generate_parser.add_argument(
        "--no-utf8-byte-mask",
        action="store_true",
        default=False,
        help="Disable masking of byte tokens that would produce invalid UTF-8.",
    )

    transformer_benchmark_parser = transformer_subparsers.add_parser(
        "benchmark-generation",
        help="Run fixed literary prompts and report generation quality metrics.",
    )
    transformer_benchmark_parser.add_argument(
        "--checkpoint", type=Path, required=True
    )
    transformer_benchmark_parser.add_argument(
        "--tokenizer", type=Path, required=True
    )
    transformer_benchmark_parser.add_argument(
        "--max-new-tokens", type=int, default=128
    )
    transformer_benchmark_parser.add_argument(
        "--temperature", type=float, default=0.8
    )
    transformer_benchmark_parser.add_argument("--top-k", type=int, default=40)
    transformer_benchmark_parser.add_argument(
        "--top-p", type=float, default=0.92
    )
    transformer_benchmark_parser.add_argument(
        "--repetition-penalty", type=float, default=1.12
    )
    transformer_benchmark_parser.add_argument("--seed", type=int, default=42)
    transformer_benchmark_parser.add_argument(
        "--greedy", action="store_true", default=False
    )
    transformer_benchmark_parser.add_argument(
        "--no-stop-on-eos", action="store_true", default=False
    )
    transformer_benchmark_parser.add_argument(
        "--device", choices=("auto", "cpu", "mps"), default="auto"
    )
    transformer_benchmark_parser.add_argument(
        "--output", type=Path, default=None
    )
    transformer_benchmark_parser.add_argument(
        "--literary-sampling",
        action="store_true",
        default=False,
        help="Same literary sampling defaults as transformer generate.",
    )
    transformer_benchmark_parser.add_argument(
        "--min-new-tokens", type=int, default=8
    )
    transformer_benchmark_parser.add_argument(
        "--no-repeat-ngram-size", type=int, default=3
    )
    transformer_benchmark_parser.add_argument(
        "--no-utf8-byte-mask",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    exit_code = 0
    try:
        if args.command == "corpus":
            corpus_dir = _corpus_directory(args)
            if args.corpus_command == "inspect":
                report = inspect_corpus(corpus_dir)
                _print_corpus_inspection(report)
                if report["status"] == "error":
                    exit_code = 1
            elif args.corpus_command == "extract":
                result = process_corpus(
                    corpus_dir,
                    force=args.force,
                    rights_declaration=args.rights_declaration,
                )
                _print_extraction_result(result, result["manifest"])
                if result["failed_count"]:
                    exit_code = 1
            elif args.corpus_command == "validate":
                report = run_validation(corpus_dir)
                report_path = write_report(
                    corpus_dir, VALIDATION_REPORT_FILENAME, report
                )
                _print_validation_report(report)
                print("Report: {}".format(report_path))
                if report["status"] == "error":
                    exit_code = 1
            elif args.corpus_command == "stats":
                report = run_statistics(corpus_dir)
                report_path = write_report(
                    corpus_dir, STATISTICS_REPORT_FILENAME, report
                )
                _print_corpus_statistics(report)
                print("Report: {}".format(report_path))
            elif args.corpus_command == "list":
                manifest = load_manifest(corpus_dir)
                print("Books: {}".format(len(manifest["books"])))
                for book in manifest["books"]:
                    print(
                        "  {}: {!r} by {} — {} chapters, {} paragraphs, {} words, "
                        "{}, extraction {}, validation {}".format(
                            book.get("book_id"),
                            book.get("title"),
                            book.get("author"),
                            book.get("chapter_count"),
                            book.get("paragraph_count"),
                            book.get("word_count"),
                            book.get("processing_status"),
                            book.get("extraction_status"),
                            book.get("validation_status"),
                        )
                    )
                    if book.get("error"):
                        print("    error: {}".format(book["error"]))
                        exit_code = 1
        if args.command == "transformer":
            if args.transformer_command == "train":
                _run_transformer_training(args, resume=False)
            elif args.transformer_command == "resume":
                _run_transformer_training(args, resume=True)
            elif args.transformer_command == "evaluate":
                _run_transformer_evaluate(args)
            elif args.transformer_command == "inspect-config":
                _run_transformer_inspect_config(args)
            elif args.transformer_command == "probe-mps":
                _run_transformer_probe_mps(args)
            elif args.transformer_command == "inspect-checkpoint":
                _run_transformer_inspect_checkpoint(args)
            elif args.transformer_command == "generate":
                _run_transformer_generate(args)
            elif args.transformer_command == "benchmark-generation":
                _run_transformer_benchmark_generation(args)
        if args.command == "prepare-dataset":
            corpus_root = _corpus_directory(args)
            tokenizer_path = _dataset_tokenizer_path(args, corpus_root)
            dataset_dir = _dataset_directory(args, corpus_root)
            dataset, manifest_path = prepare_and_save_dataset(
                corpus_root,
                tokenizer_path,
                dataset_dir,
                split_strategy=args.split_strategy,
                validation_fraction=args.validation_fraction,
                seed=args.seed,
                context_length=args.context_length,
                packing_scope=args.packing_scope,
                overwrite=args.overwrite,
            )
            for line in format_dataset_summary(dataset):
                print(line)
            print("Manifest: {}".format(manifest_path))
        elif args.command in ("inspect-dataset", "validate-dataset"):
            corpus_root = _corpus_directory(args)
            dataset_dir = _dataset_directory(args, corpus_root)
            dataset = load_prepared_dataset(
                dataset_dir,
                verify_tokenizer=True,
                tokenizer_path=args.tokenizer,
            )
            if args.command == "inspect-dataset":
                for line in format_dataset_summary(dataset):
                    print(line)
            else:
                report = validate_prepared_dataset(
                    dataset,
                    corpus_dir=None if args.skip_corpus else corpus_root,
                    tokenizer_path=args.tokenizer,
                )
                _print_dataset_validation(report)
                if report["status"] == "error":
                    exit_code = 1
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
        elif args.command == "tokenizer-train-bpe":
            corpus_root = args.corpus_dir if args.corpus_dir is not None else default_corpus_dir()
            output_path = (
                args.output
                if args.output is not None
                else corpus_root / "tokenizers" / "bpe-{}.json".format(args.vocab_size)
            )
            report_path = (
                args.report
                if args.report is not None
                else corpus_root / "reports" / "bpe-{}.json".format(args.vocab_size)
            )
            if not args.overwrite and output_path.exists():
                raise ValueError(
                    "Tokenizer file already exists (pass --overwrite to replace): {}".format(
                        output_path
                    )
                )
            tokenizer, report = train_bpe_from_corpus(
                corpus_dir=corpus_root,
                target_vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
            )
            save_tokenizer(tokenizer, output_path)
            write_json_atomic(report_path, report)
            print(
                "Trained BPE tokenizer: target={}, actual={}, merges={}, duration={:.3f}s".format(
                    report["target_vocab_size"],
                    report["actual_vocab_size"],
                    report["learned_merges"],
                    report["training_duration_seconds"],
                )
            )
            print(
                "Corpus: {} books, {} paragraphs, {} bytes -> {} tokens ({:.4f} bytes/token)".format(
                    report["source_books"],
                    report["training_paragraphs"],
                    report["initial_corpus_bytes"],
                    report["total_tokens"],
                    report["avg_bytes_per_token"],
                )
            )
            print("Stopping reason: {}".format(report["stopping_reason"]))
            print("Tokenizer saved: {}".format(output_path))
            print("Report saved: {}".format(report_path))
        elif args.command == "tokenizer-evaluate-bpe":
            corpus_root = args.corpus_dir if args.corpus_dir is not None else default_corpus_dir()
            if args.tokenizers:
                tokenizer_paths = list(args.tokenizers)
            else:
                tok_dir = corpus_root / "tokenizers"
                tokenizer_paths = sorted(tok_dir.glob("bpe-*.json")) if tok_dir.exists() else []
            if not tokenizer_paths:
                raise ValueError(
                    "No BPE tokenizers found to evaluate. Train one with tokenizer-train-bpe first."
                )
            loaded_tokenizers = []
            for path in tokenizer_paths:
                tok = load_tokenizer(path)
                if not isinstance(tok, BPETokenizer):
                    raise ValueError("Expected BPE tokenizer at {}.".format(path))
                loaded_tokenizers.append(tok)
            loaded_tokenizers.sort(key=lambda t: t.vocab_size)
            paragraphs, _ = load_corpus_paragraphs(corpus_dir=corpus_root)
            comparison = compare_tokenizers(paragraphs, loaded_tokenizers)
            report_path = (
                args.report
                if args.report is not None
                else corpus_root / "reports" / "tokenizer-comparison.json"
            )
            write_json_atomic(report_path, comparison)
            print("Evaluated {} paragraphs ({} bytes):".format(
                comparison["paragraphs"], comparison["baseline_total_bytes"]
            ))
            for entry in comparison["results"]:
                print(
                    "  {:<4} vocab={:<5} tokens={:<7} avg_len={:<7} bytes/tok={:<6} ratio={:<6}x util={}% failures={}".format(
                        entry["tokenizer_type"],
                        entry["vocab_size"],
                        entry["total_tokens"],
                        entry["avg_tokens_per_paragraph"],
                        entry["avg_bytes_per_token"],
                        entry["compression_ratio_vs_byte"],
                        entry["vocabulary_utilization_pct"],
                        entry["round_trip_failures"],
                    )
                )
            print("Comparison report: {}".format(report_path))
        elif args.command == "tokenizer-evaluate-heldout":
            corpus_root = args.corpus_dir if args.corpus_dir is not None else default_corpus_dir()
            report_dir = (
                args.report_dir
                if args.report_dir is not None
                else corpus_root / "reports" / "m2.4"
            )
            summary_path = report_dir / "leave-one-out-summary.json"
            if not args.overwrite and summary_path.exists():
                raise ValueError(
                    "Held-out summary report already exists in {} (pass --overwrite to replace).".format(
                        report_dir
                    )
                )
            books = load_books_for_heldout(corpus_root)
            if len(books) < 2:
                raise ValueError("Held-out evaluation requires at least 2 processed books.")
            if not args.overwrite:
                for book in books:
                    exp_path = report_dir / f"experiment-{book['book_id']}.json"
                    if exp_path.exists():
                        raise ValueError(
                            "Held-out experiment report already exists: {} (pass --overwrite to replace).".format(
                                exp_path
                            )
                        )
            tok_out_dir = corpus_root / "tokenizers" / "m2.4"

            def _report_progress(book_id: str, vocab_size: int) -> None:
                print(
                    "Evaluating held-out book={} vocab_size={}".format(
                        book_id, vocab_size
                    )
                )

            summary = run_leave_one_book_out_evaluation(
                books=books,
                vocab_sizes=args.vocab_sizes,
                output_tokenizer_dir=tok_out_dir,
                min_frequency=args.min_frequency,
                overwrite=args.overwrite,
                progress_callback=_report_progress,
            )
            for exp in summary["experiments"]:
                eval_id = exp["evaluation_book"]["book_id"]
                write_json_atomic(report_dir / f"experiment-{eval_id}.json", exp)
            write_json_atomic(summary_path, summary)
            print("Saved held-out summary report to {}".format(summary_path))
            print(
                "Completed {}/{} held-out experiments (failed: {}).".format(
                    summary["successful_experiments_count"],
                    summary["processed_books_count"],
                    summary["failed_experiments_count"],
                )
            )
            for vocab_key, agg in summary["aggregate_metrics"].items():
                print(
                    "  BPE-{}: weighted_bpt={:.4f}, mean_bpt={:.4f}, median_bpt={:.4f}, bytes={}, tokens={}".format(
                        vocab_key,
                        agg["byte_weighted_bytes_per_token"],
                        agg["mean_per_book_bytes_per_token"],
                        agg["median_per_book_bytes_per_token"],
                        agg["total_held_out_bytes"],
                        agg["total_held_out_tokens"],
                    )
                )
        elif args.command == "tokenizer-benchmark":
            corpus_root = args.corpus_dir if args.corpus_dir is not None else default_corpus_dir()
            report_path = (
                args.report
                if args.report is not None
                else corpus_root / "reports" / "m2.4" / "long-input-benchmark.json"
            )
            if not args.overwrite and report_path.exists():
                raise ValueError(
                    "Benchmark report already exists (pass --overwrite to replace): {}".format(
                        report_path
                    )
                )
            if args.tokenizers:
                tokenizer_paths = list(args.tokenizers)
            else:
                tok_dir = corpus_root / "tokenizers"
                tokenizer_paths = sorted(tok_dir.glob("bpe-*.json")) if tok_dir.exists() else []
            tokenizers_list = [("byte", ByteTokenizer())]
            for path in tokenizer_paths:
                tok = load_tokenizer(path)
                if isinstance(tok, BPETokenizer):
                    tokenizers_list.append((path.stem, tok))
            bench_report = run_long_input_benchmarks(tokenizers_list)
            write_json_atomic(report_path, bench_report)
            print("Saved benchmark report to {}".format(report_path))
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
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
