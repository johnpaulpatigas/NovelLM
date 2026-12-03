"""Filesystem and JSON helpers for the external NovelLM corpus workspace."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Union


class CorpusError(ValueError):
    """Raised when corpus processing cannot proceed safely."""


def default_corpus_dir() -> Path:
    """Return the external corpus directory, honoring NOVELLM_CORPUS_DIR."""
    configured = os.environ.get("NOVELLM_CORPUS_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Developer" / "NovelLM-Corpus"


def corpus_paths(corpus_dir: Union[str, Path]) -> Dict[str, Path]:
    """Return the standard corpus workspace paths."""
    root = Path(corpus_dir).expanduser()
    return {
        "root": root,
        "raw": root / "raw",
        "processed": root / "processed",
        "metadata": root / "metadata",
        "reports": root / "reports",
    }


def ensure_corpus_dirs(corpus_dir: Union[str, Path]) -> Dict[str, Path]:
    """Create the writable external corpus directories without touching raw files."""
    paths = corpus_paths(corpus_dir)
    for key in ("raw", "processed", "metadata", "reports"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def sha256_file(path: Union[str, Path]) -> str:
    """Return the SHA-256 digest of a file without modifying it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    """Return a UTC timestamp with a trailing Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _reject_duplicate_keys(pairs: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CorpusError("JSON contains duplicate key {!r}.".format(key))
        result[key] = value
    return result


def _reject_non_finite(value: str) -> Any:
    raise CorpusError("JSON contains unsupported numeric constant {}.".format(value))


def read_json(path: Union[str, Path]) -> Any:
    """Read strict UTF-8 JSON, rejecting duplicate keys and non-finite numbers."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CorpusError("{} is not valid UTF-8: {}.".format(source, exc.reason)) from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except json.JSONDecodeError as exc:
        raise CorpusError("{} is not valid JSON: {}.".format(source, exc.msg)) from exc


def write_json_atomic(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    """Write deterministic JSON atomically, creating parent directories."""
    destination = Path(path)
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(destination.name),
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination
