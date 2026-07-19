"""Document text extraction for supported upload types (.txt, .md, .pdf)."""

from __future__ import annotations

import io
from pathlib import PurePosixPath, PureWindowsPath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".pdf"})


class DocumentParsingError(Exception):
    """Raised when an uploaded document cannot be converted to text."""


class UnsupportedFileTypeError(DocumentParsingError):
    """Raised when the uploaded file has an unsupported extension."""


def file_extension(filename: str) -> str:
    """Return the lowercase extension of an uploaded filename.

    Handles both POSIX and Windows style paths defensively, since the
    filename is client-supplied.
    """
    name = PureWindowsPath(filename).name  # strips any windows-style directories
    return PurePosixPath(name).suffix.lower()


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded document.

    Args:
        filename: The client-supplied filename (used to pick a parser).
        data: Raw file bytes.

    Returns:
        The extracted text, stripped of leading/trailing whitespace.

    Raises:
        UnsupportedFileTypeError: If the extension is not supported.
        DocumentParsingError: If the file cannot be parsed or contains no text.
    """
    extension = file_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type {extension or '(none)'!r}. Supported types: {supported}."
        )

    text = _extract_pdf(data) if extension == ".pdf" else _extract_plain_text(data)

    text = text.strip()
    if not text:
        raise DocumentParsingError(
            "No text could be extracted from the document. "
            "It may be empty or contain only images."
        )
    return text


def _extract_plain_text(data: bytes) -> str:
    """Decode a text file, preferring UTF-8 with a Latin-1 fallback."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Latin-1 never fails to decode; it is a lossless byte -> char mapping,
        # which is a reasonable fallback for legacy-encoded text files.
        return data.decode("latin-1")


def _extract_pdf(data: bytes) -> str:
    """Extract text from every page of a PDF."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentParsingError("Encrypted PDFs are not supported.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumentParsingError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError) as exc:
        raise DocumentParsingError(f"Could not read PDF: {exc}") from exc
    return "\n\n".join(pages)
