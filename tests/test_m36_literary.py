"""Tests for M3.6 literary language learning and evaluation components."""

from __future__ import annotations

from pathlib import Path

from novellm.dataset.preparation import prepare_dataset
from novellm.evaluation.literary import (
    FIXED_LITERARY_PROMPTS,
    distinct_ngram_ratio,
    evaluate_generated_text,
    ngram_overlap_rate,
    repeated_ngram_rate,
)
from novellm.model.config import TransformerConfig
from novellm.training.transformer_config import TransformerTrainingConfig
from novellm.training.transformer_engine import build_transformer_engine


def test_literary_small_config_preset() -> None:
    cfg = TransformerConfig.for_novellm_literary_small()
    assert cfg.vocab_size == 2048
    assert cfg.d_model == 256
    assert cfg.n_heads == 8
    assert cfg.d_ff == 1024
    assert cfg.n_layers == 4
    assert cfg.max_seq_len == 256


def test_best_checkpoint_and_throughput_logged(
    tmp_path: Path, synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    dataset = prepare_dataset(
        synthetic_corpus,
        synthetic_tokenizer_path,
        context_length=32,
    )
    ckpt_dir = tmp_path / "ckpts"
    log_path = tmp_path / "train.jsonl"
    training_cfg = TransformerTrainingConfig(
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        seed=17,
        device="cpu",
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )
    model_cfg = TransformerConfig(
        vocab_size=2048,
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_layers=1,
        max_seq_len=32,
        pad_token_id=256,
    )
    engine = build_transformer_engine(
        dataset,
        training_cfg,
        model_config=model_cfg,
    )
    records = engine.train()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "best.pt").exists()
    step_records = [r for r in records if r.get("event") == "update"]
    assert step_records
    assert step_records[0]["tokens_per_second"] > 0.0


def test_literary_evaluation_metrics() -> None:
    assert len(FIXED_LITERARY_PROMPTS) >= 5
    text = "The rain fell softly. The wind blew coldly across the dark harbor."
    metrics = evaluate_generated_text(text, reference_text=text, memorization_n=4)
    assert metrics["word_count"] == 12.0
    assert metrics["sentence_endings"] == 2.0
    assert metrics["distinct_1"] > 0.5
    assert metrics["memorization_overlap"] == 1.0

    rep = repeated_ngram_rate(["a", "b", "c", "a", "b", "c"], 3)
    assert rep > 0.0
    assert distinct_ngram_ratio(["a", "b", "c"], 2) == 1.0
    assert ngram_overlap_rate(["x", "y", "z"], ["a", "b", "c"], n=2) == 0.0
