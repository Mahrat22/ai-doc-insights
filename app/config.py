"""Application configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "claude-opus-4-8"
DEFAULT_DB_PATH = "analyses.db"
DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB upload cap
DEFAULT_MAX_DOC_CHARS = 200_000  # ~50k tokens of extracted text
DEFAULT_HISTORY_LIMIT = 50


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings.

    The Anthropic API key itself is intentionally *not* stored here: the
    Anthropic SDK reads ``ANTHROPIC_API_KEY`` from the environment on its own,
    so the key never travels through application code.
    """

    model: str = DEFAULT_MODEL
    db_path: Path = Path(DEFAULT_DB_PATH)
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS
    history_limit: int = DEFAULT_HISTORY_LIMIT

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model=os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL),
            db_path=Path(os.environ.get("DATABASE_PATH", DEFAULT_DB_PATH)),
            max_file_bytes=int(os.environ.get("MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES)),
            max_doc_chars=int(os.environ.get("MAX_DOC_CHARS", DEFAULT_MAX_DOC_CHARS)),
            history_limit=int(os.environ.get("HISTORY_LIMIT", DEFAULT_HISTORY_LIMIT)),
        )
