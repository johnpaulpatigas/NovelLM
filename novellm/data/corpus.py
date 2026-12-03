"""Load the small, locally supplied sample corpus."""

from pathlib import Path


def load_corpus(path: Path) -> str:
    """Load UTF-8 text and normalize CRLF/CR line endings to LF.

    All other content, including spaces and paragraph boundaries, is preserved.
    """
    with path.open("r", encoding="utf-8", newline="") as corpus_file:
        text = corpus_file.read()
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sample_corpus_path() -> Path:
    """Return the path to the project's original sample corpus."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "sample" / "sample.txt"


def load_sample_corpus() -> str:
    """Load the bundled synthetic sample corpus."""
    return load_corpus(sample_corpus_path())
