"""Tests for M3.5 autoregressive text generation, sampling, and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from novellm.generation import (
    GENERATED_PARAGRAPH_BREAK,
    GenerationConfig,
    apply_generation_sampling_masks,
    apply_no_repeat_ngram,
    apply_repetition_penalty,
    decode_generated_tokens,
    generate_text,
    load_model_for_generation,
    make_generator,
    sample_next_token,
)
from novellm.generation.generator import apply_utf8_byte_continuation_mask
from novellm.generation.literary_benchmark import benchmark_literary_generation
from novellm.model import NovelLM, TransformerConfig
from novellm.tokenizer import ByteTokenizer, save_tokenizer
from novellm.tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SEP_TOKEN,
)
from novellm.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_FORMAT_VERSION,
    save_transformer_checkpoint,
    tokenizer_identity_from_artifact,
)
from tests.test_bpe import train_bpe


def _small_model(max_seq_len: int = 16, vocab_size: int = 260) -> NovelLM:
    config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_heads=2,
        d_ff=32,
        n_layers=1,
        max_seq_len=max_seq_len,
        dropout=0.0,
        pad_token_id=256,
    )
    torch.manual_seed(42)
    model = NovelLM(config)
    # Keep random synthetic weights biased toward printable ASCII bytes (32..126)
    # so ByteTokenizer.decode() produces valid UTF-8 in generation tests.
    with torch.no_grad():
        model.vocabulary_projection.weight[:32, :].zero_()
        model.vocabulary_projection.weight[127:, :].zero_()
        model.vocabulary_projection.weight[32:127, :] *= 50.0
    return model


def _write_synthetic_checkpoint(
    path: Path, model: NovelLM, tokenizer_path: Path
) -> Path:
    save_tokenizer(ByteTokenizer(), tokenizer_path)
    tokenizer_identity = tokenizer_identity_from_artifact(tokenizer_path)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at_utc": "2026-01-01T00:00:00+00:00",
        "model_config": model.config.to_dict(),
        "training_config": {
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "adam_epsilon": 1e-8,
            "gradient_clip_norm": 1.0,
            "gradient_accumulation_steps": 1,
            "warmup_steps": 0,
            "lr_decay": "constant",
            "min_lr_ratio": 0.1,
            "seed": 42,
        },
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state": {},
        "scheduler_state": {},
        "progress": {
            "epoch": 1,
            "batches_in_epoch": 1,
            "optimizer_updates": 1,
            "micro_batches_seen": 1,
            "tokens_seen": 16,
            "epoch_train_loss_sum": 1.0,
            "epoch_train_tokens": 16,
            "epoch_duration_seconds": 0.1,
            "best_validation_loss": None,
        },
        "history": [],
        "rng_state": {},
        "dataset_identity": {"fingerprint": "synthetic"},
        "tokenizer_identity": tokenizer_identity,
        "environment": {"device": "cpu"},
    }
    save_transformer_checkpoint(path, payload)
    return path


def test_generation_config_validation() -> None:
    cfg = GenerationConfig(max_new_tokens=10, temperature=0.8, top_k=5, seed=123)
    assert cfg.max_new_tokens == 10
    assert cfg.temperature == 0.8
    assert cfg.top_k == 5
    assert cfg.seed == 123

    for kwargs in (
        {"max_new_tokens": -1},
        {"max_new_tokens": True},
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"top_k": -1},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"repetition_penalty": 0.9},
        {"seed": -1},
        {"greedy": "yes"},
        {"stop_on_eos": 1},
        {"min_new_tokens": -1},
        {"no_repeat_ngram_size": -1},
        {"max_new_tokens": 5, "min_new_tokens": 6},
        {"mask_invalid_utf8_bytes": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            GenerationConfig(**kwargs)


def test_sampling_greedy_temperature_topk_and_nonfinite() -> None:
    logits = torch.tensor([1.0, 5.0, 2.0, -3.0])
    assert sample_next_token(logits, greedy=True) == 1
    assert sample_next_token(logits, temperature=0.0) == 1

    # Top-k = 1 must always pick the argmax even with high temperature.
    gen = make_generator(7)
    for _ in range(5):
        assert sample_next_token(logits, temperature=2.0, top_k=1, generator=gen) == 1

    # Non-finite logits must be rejected.
    with pytest.raises(ValueError):
        sample_next_token(torch.tensor([1.0, float("nan"), 2.0]))
    with pytest.raises(ValueError):
        sample_next_token(torch.tensor([1.0, float("inf"), 2.0]))
    with pytest.raises(ValueError):
        sample_next_token(torch.tensor([float("-inf"), float("-inf")]))

    # Top-p must keep at least one token.
    logits_wide = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert sample_next_token(logits_wide, temperature=1.0, top_p=0.5, greedy=True) == 0


def test_repetition_penalty_reduces_repeated_token() -> None:
    logits = torch.tensor([10.0, 8.0, 1.0, 1.0])
    assert sample_next_token(logits, greedy=True) == 0
    apply_repetition_penalty(logits, [0], penalty=4.0)
    assert sample_next_token(logits, greedy=True) == 1


def test_no_repeat_ngram_blocks_repeated_bigram() -> None:
    logits = torch.tensor([1.0, 10.0, 8.0])
    apply_no_repeat_ngram(logits, [2, 1, 2], ngram_size=2)
    assert sample_next_token(logits, greedy=True) == 2


def test_min_new_tokens_prevents_immediate_eos() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    eos_id = tokenizer.special_tokens.id_for_token(EOS_TOKEN)

    orig_forward = model.forward

    def _eos_forward(input_ids: torch.Tensor) -> torch.Tensor:
        logits = orig_forward(input_ids)
        logits[..., eos_id] = 100.0
        return logits

    model.forward = _eos_forward  # type: ignore[method-assign]

    res = generate_text(
        model,
        tokenizer,
        "Hi",
        GenerationConfig(
            max_new_tokens=10,
            greedy=True,
            stop_on_eos=True,
            min_new_tokens=3,
        ),
    )
    assert res.generated_token_count >= 3
    assert res.stopped_on_eos is False or res.generated_token_count >= 3


def test_utf8_byte_continuation_mask_blocks_invalid_singleton() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    vocab_size = model.config.vocab_size
    logits = torch.zeros(vocab_size, dtype=torch.float32)
    invalid_byte = 0xFF
    logits[invalid_byte] = 100.0
    logits[65] = 50.0
    masked = logits.clone()
    assert apply_utf8_byte_continuation_mask(masked, tokenizer, [])
    assert sample_next_token(masked, greedy=True) == 65


def test_seed_reproducibility_and_global_rng_isolation() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    prompt = "The rain"

    torch.manual_seed(999)
    before_state = torch.get_rng_state()

    res1 = generate_text(
        model,
        tokenizer,
        prompt,
        GenerationConfig(max_new_tokens=12, temperature=1.0, top_k=20, seed=1234),
    )
    res2 = generate_text(
        model,
        tokenizer,
        prompt,
        GenerationConfig(max_new_tokens=12, temperature=1.0, top_k=20, seed=1234),
    )
    after_state = torch.get_rng_state()

    assert res1.text == res2.text
    assert torch.equal(before_state, after_state)

    res3 = generate_text(
        model,
        tokenizer,
        prompt,
        GenerationConfig(max_new_tokens=12, temperature=1.0, top_k=20, seed=5678),
    )
    # With different seeds on a 260-vocab model, 12 tokens should differ.
    assert res1.generated_text != res3.generated_text


def test_basic_generation_prompt_preservation_and_limits() -> None:
    model = _small_model(max_seq_len=16)
    tokenizer = ByteTokenizer()
    prompt = "Hello"

    res_zero = generate_text(
        model, tokenizer, prompt, GenerationConfig(max_new_tokens=0)
    )
    assert res_zero.text == prompt
    assert res_zero.generated_text == ""
    assert res_zero.generated_token_count == 0

    res = generate_text(
        model,
        tokenizer,
        prompt,
        GenerationConfig(max_new_tokens=10, greedy=True),
    )
    assert res.prompt == prompt
    assert res.text.startswith(prompt)
    assert res.generated_token_count <= 10
    assert res.prompt_truncated is False


def test_context_window_truncation_and_sliding_window() -> None:
    model = _small_model(max_seq_len=8)
    tokenizer = ByteTokenizer()
    long_prompt = "0123456789ABCDEF"  # 16 bytes > max_seq_len=8

    res = generate_text(
        model,
        tokenizer,
        long_prompt,
        GenerationConfig(max_new_tokens=6, greedy=True),
    )
    assert res.prompt == long_prompt
    assert res.text.startswith(long_prompt)
    assert res.prompt_truncated is True
    assert res.prompt_token_count == 16
    assert res.generated_token_count <= 6


def test_empty_prompt_behavior() -> None:
    model = _small_model(max_seq_len=16)
    tokenizer = ByteTokenizer()

    res = generate_text(
        model,
        tokenizer,
        "",
        GenerationConfig(max_new_tokens=5, greedy=True),
    )
    assert res.prompt == ""
    assert res.prompt_token_count == 0
    assert res.text == res.generated_text


def test_mode_restoration_and_no_parameter_mutation() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    before_params = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.train()
    generate_text(model, tokenizer, "Test", GenerationConfig(max_new_tokens=4, greedy=True))
    assert model.training is True

    model.eval()
    generate_text(model, tokenizer, "Test", GenerationConfig(max_new_tokens=4, greedy=True))
    assert model.training is False

    for k, v in model.state_dict().items():
        assert torch.equal(v, before_params[k])


def test_special_tokens_pad_never_generated_and_eos_stops() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    pad_id = tokenizer.special_tokens.id_for_token(PAD_TOKEN)
    bos_id = tokenizer.special_tokens.id_for_token(BOS_TOKEN)
    eos_id = tokenizer.special_tokens.id_for_token(EOS_TOKEN)

    # Bias the model's output logits heavily toward EOS.
    orig_forward = model.forward
    orig_cached = model.forward_with_kv_cache

    def _bias_eos(logits: torch.Tensor) -> torch.Tensor:
        logits = logits.clone()
        logits[..., eos_id] = 100.0
        return logits

    def _eos_forward(input_ids: torch.Tensor) -> torch.Tensor:
        return _bias_eos(orig_forward(input_ids))

    def _eos_forward_cached(
        token_ids: torch.Tensor,
        past_key_values,
        *,
        position_offset: int = 0,
    ):
        logits, present = orig_cached(
            token_ids, past_key_values, position_offset=position_offset
        )
        return _bias_eos(logits), present

    model.forward = _eos_forward  # type: ignore[method-assign]
    model.forward_with_kv_cache = _eos_forward_cached  # type: ignore[method-assign]

    res = generate_text(
        model,
        tokenizer,
        "Hi",
        GenerationConfig(max_new_tokens=10, greedy=True, stop_on_eos=True),
    )
    assert res.stopped_on_eos is True
    assert res.generated_token_count == 0
    assert EOS_TOKEN not in res.text
    assert PAD_TOKEN not in res.text
    assert BOS_TOKEN not in res.generated_text
    assert pad_id != eos_id
    assert bos_id != eos_id


def test_sampling_masks_suppress_pad_and_bos_but_not_sep() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    vocab_size = model.config.vocab_size
    pad_id = tokenizer.special_tokens.id_for_token(PAD_TOKEN)
    bos_id = tokenizer.special_tokens.id_for_token(BOS_TOKEN)
    sep_id = tokenizer.special_tokens.id_for_token(SEP_TOKEN)

    logits = torch.zeros(vocab_size, dtype=torch.float32)
    logits[pad_id] = 100.0
    logits[bos_id] = 90.0
    logits[sep_id] = 80.0
    logits[65] = 10.0
    masked = logits.clone()
    apply_generation_sampling_masks(masked, model, tokenizer)
    assert sample_next_token(masked, greedy=True) == sep_id

    logits[sep_id] = 5.0
    masked = logits.clone()
    apply_generation_sampling_masks(masked, model, tokenizer)
    assert sample_next_token(masked, greedy=True) == 65


def test_decode_generated_tokens_sep_flushes_paragraph_boundary() -> None:
    tokenizer = ByteTokenizer()
    sep_id = tokenizer.special_tokens.id_for_token(SEP_TOKEN)
    left = tokenizer.encode("Left")
    right = tokenizer.encode("Right")
    decoded = decode_generated_tokens(tokenizer, left + [sep_id] + right)
    assert decoded == "Left" + GENERATED_PARAGRAPH_BREAK + "Right"


def test_decode_generated_tokens_omits_pad_bos_eos_and_flushes_at_sep() -> None:
    tokenizer = ByteTokenizer()
    pad_id = tokenizer.special_tokens.id_for_token(PAD_TOKEN)
    bos_id = tokenizer.special_tokens.id_for_token(BOS_TOKEN)
    eos_id = tokenizer.special_tokens.id_for_token(EOS_TOKEN)
    sep_id = tokenizer.special_tokens.id_for_token(SEP_TOKEN)
    stream = (
        tokenizer.encode("A")
        + [bos_id, pad_id]
        + tokenizer.encode("B")
        + [sep_id]
        + tokenizer.encode("C")
        + [eos_id]
    )
    decoded = decode_generated_tokens(tokenizer, stream)
    assert decoded == "AB" + GENERATED_PARAGRAPH_BREAK + "C"
    assert PAD_TOKEN not in decoded
    assert BOS_TOKEN not in decoded
    assert EOS_TOKEN not in decoded
    assert SEP_TOKEN not in decoded


def test_decode_generated_tokens_bpe_sep_avoids_cross_paragraph_byte_glue() -> None:
    paragraphs = ["alpha block", "beta block"] * 4
    tok, _ = train_bpe(paragraphs, target_vocab_size=280, min_frequency=2)
    sep_id = tok.special_token_id(SEP_TOKEN)
    left = tok.encode("first")
    right = tok.encode("second")
    glued = decode_generated_tokens(tok, left + [sep_id] + right)
    naive = tok.decode(left + [sep_id] + right)
    assert GENERATED_PARAGRAPH_BREAK in glued
    assert naive == "firstsecond" or "firstsecond" in naive.replace(" ", "")
    assert glued == "first" + GENERATED_PARAGRAPH_BREAK + "second"


def test_checkpoint_loading_and_vocab_mismatch(tmp_path: Path) -> None:
    model = _small_model(vocab_size=260)
    tok_path = tmp_path / "tokenizer.json"
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "ckpt.pt", model, tok_path)
    tokenizer = ByteTokenizer()

    loaded_model, _ = load_model_for_generation(
        ckpt_path, tokenizer=tokenizer, tokenizer_path=tok_path, device="cpu"
    )
    res = generate_text(
        loaded_model,
        tokenizer,
        "Rain",
        GenerationConfig(max_new_tokens=5, greedy=True),
    )
    assert res.text.startswith("Rain")

    # Vocab mismatch must fail.
    bad_model = _small_model(vocab_size=300)
    with pytest.raises(ValueError, match="vocab_size"):
        generate_text(bad_model, tokenizer, "Rain")


def test_checkpoint_rejects_tokenizer_with_matching_vocab_but_different_identity(
    tmp_path: Path,
) -> None:
    model = _small_model(vocab_size=260)
    tok_path = tmp_path / "tokenizer.json"
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "ckpt.pt", model, tok_path)
    other_path = tmp_path / "other.json"
    save_tokenizer(ByteTokenizer(), other_path)

    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="tokenizer_identity"):
        load_model_for_generation(
            ckpt_path,
            tokenizer=tokenizer,
            tokenizer_path=other_path,
            device="cpu",
        )


def test_load_model_requires_tokenizer_path_when_tokenizer_provided(
    tmp_path: Path,
) -> None:
    model = _small_model(vocab_size=260)
    tok_path = tmp_path / "tokenizer.json"
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "ckpt.pt", model, tok_path)
    with pytest.raises(ValueError, match="tokenizer_path is required"):
        load_model_for_generation(
            ckpt_path, tokenizer=ByteTokenizer(), device="cpu"
        )


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
def test_mps_generation() -> None:
    model = _small_model().to("mps")
    tokenizer = ByteTokenizer()
    res = generate_text(
        model,
        tokenizer,
        "Moonlight",
        GenerationConfig(max_new_tokens=6, temperature=0.8, top_k=10, seed=42),
    )
    assert res.device.startswith("mps")
    assert res.text.startswith("Moonlight")


def test_cli_transformer_generate_and_output_file(tmp_path: Path) -> None:
    model = _small_model(vocab_size=260)
    tok_path = tmp_path / "tokenizer.json"
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "ckpt.pt", model, tok_path)
    out_path = tmp_path / "out" / "generated.txt"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "novellm",
            "transformer",
            "generate",
            "--checkpoint",
            str(ckpt_path),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "The rain",
            "--max-new-tokens",
            "5",
            "--greedy",
            "--device",
            "cpu",
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert content.startswith("The rain")
    assert "# generated" in proc.stderr


def test_cli_transformer_generate_literary_sampling_flag(tmp_path: Path) -> None:
    model = _small_model(vocab_size=260)
    tok_path = tmp_path / "tokenizer.json"
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "ckpt.pt", model, tok_path)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "novellm",
            "transformer",
            "generate",
            "--checkpoint",
            str(ckpt_path),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "Hi",
            "--max-new-tokens",
            "3",
            "--literary-sampling",
            "--quiet",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("Hi")


def test_literary_generation_benchmark_runs_fixed_prompts() -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    report = benchmark_literary_generation(
        model,
        tokenizer,
        GenerationConfig(max_new_tokens=4, greedy=True),
    )
    assert len(report.samples) >= 5
    assert report.summary["prompt_count"] == float(len(report.samples))
    assert all(
        sample.result.generated_token_count <= 4 for sample in report.samples
    )
