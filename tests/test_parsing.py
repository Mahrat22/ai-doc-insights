"""Tests for document text extraction."""

from __future__ import annotations

import pytest

from app.parsing import (
    DocumentParsingError,
    UnsupportedFileTypeError,
    extract_text,
    file_extension,
)
from tests.conftest import make_corrupt_pdf, make_pdf


class TestFileExtension:
    def test_simple(self):
        assert file_extension("report.txt") == ".txt"

    def test_uppercase_normalized(self):
        assert file_extension("REPORT.PDF") == ".pdf"

    def test_no_extension(self):
        assert file_extension("README") == ""

    def test_strips_directories(self):
        assert file_extension("C:\\Users\\evil\\..\\notes.md") == ".md"
        assert file_extension("some/dir/notes.txt") == ".txt"


class TestPlainText:
    def test_utf8(self):
        assert extract_text("notes.txt", "héllo wörld".encode()) == "héllo wörld"

    def test_latin1_fallback(self):
        data = "café résumé".encode("latin-1")
        assert extract_text("legacy.txt", data) == "café résumé"

    def test_markdown_supported(self):
        assert extract_text("doc.md", b"# Title\n\nBody text") == "# Title\n\nBody text"

    def test_whitespace_only_rejected(self):
        with pytest.raises(DocumentParsingError, match="No text could be extracted"):
            extract_text("empty.txt", b"   \n\t  ")

    def test_empty_rejected(self):
        with pytest.raises(DocumentParsingError):
            extract_text("empty.txt", b"")


class TestPdf:
    def test_extracts_text(self):
        pdf = make_pdf("Hello PDF world")
        assert "Hello PDF world" in extract_text("doc.pdf", pdf)

    def test_special_characters_escaped(self):
        pdf = make_pdf("Revenue (net) grew")
        assert "Revenue (net) grew" in extract_text("doc.pdf", pdf)

    def test_corrupt_pdf_rejected(self):
        with pytest.raises(DocumentParsingError, match="Could not read PDF"):
            extract_text("bad.pdf", make_corrupt_pdf())

    def test_textless_pdf_rejected(self):
        pdf = make_pdf("")
        with pytest.raises(DocumentParsingError, match="No text could be extracted"):
            extract_text("blank.pdf", pdf)


class TestUnsupportedTypes:
    @pytest.mark.parametrize("filename", ["image.png", "sheet.xlsx", "archive.zip", "noext"])
    def test_rejected(self, filename: str):
        with pytest.raises(UnsupportedFileTypeError):
            extract_text(filename, b"data")
