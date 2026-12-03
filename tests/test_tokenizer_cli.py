"""Tests for tokenizer inspection commands on the NovelLM CLI."""

import sys

import pytest

from novellm.__main__ import main
from novellm.tokenizer import ByteTokenizer


def _run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, *arguments: str):
    monkeypatch.setattr(sys, "argv", ["novellm", *arguments])
    code = main()
    captured = capsys.readouterr()
    assert code == 0
    return captured


def test_tokenizer_info_reports_foundation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured = _run(monkeypatch, capsys, "tokenizer-info")
    assert "Tokenizer type: byte" in captured.out
    assert "Vocabulary size: 260" in captured.out
    assert "Base byte vocabulary size: 256" in captured.out
    assert "<|pad|> = 256" in captured.out
    assert "<|bos|> = 257" in captured.out
    assert "<|eos|> = 258" in captured.out
    assert "<|sep|> = 259" in captured.out
    assert "Learned BPE merges: 0" in captured.out


def test_tokenizer_encode_prints_ids_and_decoded_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    text = "She couldn't believe it."
    captured = _run(monkeypatch, capsys, "tokenizer-encode", text)
    encoded = ByteTokenizer().encode(text)
    assert "Encoded token IDs: {}".format(encoded) in captured.out
    assert "Decoded text: {!r}".format(text) in captured.out


def test_tokenizer_decode_accepts_ids(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured = _run(monkeypatch, capsys, "tokenizer-decode", "83", "104", "101")
    assert "Decoded text: 'She'" in captured.out


def test_tokenizer_decode_special_is_explicit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured = _run(
        monkeypatch, capsys, "tokenizer-decode", "--include-special", "257"
    )
    assert "Decoded text: '<|bos|>'" in captured.out


def test_tokenizer_decode_rejects_invalid_ids(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(sys, "argv", ["novellm", "tokenizer-decode", "999"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "outside the vocabulary range" in captured.err


def test_tokenizer_help_lists_commands(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(sys, "argv", ["novellm", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "tokenizer-info" in captured.out
    assert "tokenizer-encode" in captured.out
    assert "tokenizer-decode" in captured.out
