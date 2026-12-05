"""Small in-memory datasets and configs for Transformer training tests.

These helpers use the real M3.1 dataset dataclasses and batching functions while
avoiding the cost of training a real BPE tokenizer for every test.  Token IDs
are synthetic integers; no literary text is involved.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from novellm.dataset import (
    DatasetConfig,
    DatasetSplit,
    PreparedDataset,
    TokenSequence,
    TokenizerReference,
)
from novellm.model import TransformerConfig
from novellm.tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SEP_TOKEN,
)
from novellm.training.transformer_config import TransformerTrainingConfig


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_sequences(
    split_name: str,
    count: int,
    context_length: int,
    vocab_size: int,
    tokenizer: TokenizerReference,
    seed: int,
) -> List[TokenSequence]:
    rng = random.Random(seed)
    sequences: List[TokenSequence] = []
    for index in range(count):
        length = context_length + 1 if index % 3 else max(3, context_length // 2)
        tokens = tuple(
            rng.randint(260, vocab_size - 1) for _ in range(length)
        )
        sequences.append(
            TokenSequence(
                sequence_id=index,
                tokens=tokens,
                book_id="book-{}".format(index % 2),
                book_title="Synthetic Book",
                chapter_index=index // 2,
                chapter_id="chapter-{}".format(index // 2),
                chapter_title="Synthetic Chapter",
                paragraph_index=index,
                paragraph_id="paragraph-{}".format(index),
                kind="paragraph",
                original_text_length=length * 4,
                raw_text_length=length * 4,
                paragraph_token_count=length,
                window_index=0,
                window_count=1,
                tokenizer_id=tokenizer.identifier,
                tokenizer_version=str(tokenizer.format_version),
            )
        )
    return sequences


def make_tiny_dataset(
    *,
    context_length: int = 8,
    train_sequences: int = 7,
    validation_sequences: int = 3,
    vocab_size: int = 512,
    seed: int = 17,
) -> PreparedDataset:
    """Build a deterministic in-memory PreparedDataset for training tests."""
    special_tokens = (
        (PAD_TOKEN, 256),
        (BOS_TOKEN, 257),
        (EOS_TOKEN, 258),
        (SEP_TOKEN, 259),
    )
    tokenizer = TokenizerReference(
        path="synthetic/tokenizer.json",
        identifier="synthetic-bpe-{}".format(vocab_size),
        sha256=_digest("synthetic-tokenizer-{}".format(vocab_size)),
        integrity_digest=_digest("synthetic-tokenizer-integrity"),
        format="novellm-bpe-tokenizer",
        format_version=1,
        algorithm_version="1",
        vocab_size=vocab_size,
        base_vocabulary_size=256,
        special_tokens=special_tokens,
        learned_merges=vocab_size - 260,
    )
    config = DatasetConfig(
        context_length=context_length,
        split_strategy="chapter",
        validation_fraction=0.25,
        seed=seed,
    )
    train = DatasetSplit(
        "train",
        tuple(
            _make_sequences(
                "train",
                train_sequences,
                context_length,
                vocab_size,
                tokenizer,
                seed,
            )
        ),
    )
    validation = DatasetSplit(
        "validation",
        tuple(
            _make_sequences(
                "validation",
                validation_sequences,
                context_length,
                vocab_size,
                tokenizer,
                seed + 1,
            )
        ),
    )
    return PreparedDataset(
        tokenizer=tokenizer,
        config=config,
        train=train,
        validation=validation,
        corpus={},
        statistics={},
    )


def make_tiny_model_config(
    dataset: PreparedDataset, **overrides: Any
) -> TransformerConfig:
    values: Dict[str, Any] = {
        "vocab_size": dataset.tokenizer.vocab_size,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "n_layers": 1,
        "max_seq_len": dataset.config.context_length,
        "dropout": 0.0,
        "layer_norm_eps": 1e-5,
        "pad_token_id": dataset.pad_token_id,
    }
    values.update(overrides)
    return TransformerConfig(**values)


def make_tiny_training_config(
    tmp_path: Path, **overrides: Any
) -> TransformerTrainingConfig:
    values: Dict[str, Any] = {
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 3e-4,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "gradient_clip_norm": 1.0,
        "gradient_accumulation_steps": 2,
        "warmup_steps": 2,
        "lr_decay": "cosine",
        "min_lr_ratio": 0.0,
        "seed": 17,
        "device": "cpu",
        "deterministic": False,
        "checkpoint_interval": 0,
        "logging_interval": 1,
        "checkpoint_dir": Path(tmp_path) / "checkpoints",
        "log_path": Path(tmp_path) / "training.jsonl",
        "validation_batch_limit": None,
    }
    values.update(overrides)
    return TransformerTrainingConfig(**values)
