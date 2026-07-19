"""Shared fixtures and helpers for the test suite.

No test in this suite requires a network connection or an ANTHROPIC_API_KEY:
the Claude integration is exercised against fake SDK clients, and the API
tests inject a fake `DocumentAnalyzer` through `create_app`.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.analyzer import AnalyzerError, DocumentAnalyzer
from app.config import Settings
from app.main import create_app
from app.schemas import AnalysisResult
from app.storage import AnalysisStore

SAMPLE_RESULT = AnalysisResult(
    summary="A quarterly report showing strong growth and two open risks.",
    key_points=[
        "Revenue grew 18% quarter over quarter.",
        "Churn decreased for the third consecutive quarter.",
        "Two supply-chain risks remain unresolved.",
    ],
    sentiment="positive",
    tone="formal and analytical",
    action_items=["Schedule a supply-chain risk review before Q3."],
)


class FakeAnalyzer:
    """Test double implementing the DocumentAnalyzer protocol."""

    def __init__(
        self,
        result: AnalysisResult = SAMPLE_RESULT,
        error: AnalyzerError | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def analyze(self, text: str, filename: str) -> AnalysisResult:
        self.calls.append((text, filename))
        if self.error is not None:
            raise self.error
        return self.result


def make_pdf(text: str) -> bytes:
    """Build a minimal, valid single-page PDF containing `text`.

    Byte offsets for the xref table are computed programmatically so the
    produced file is always well-formed and readable by pypdf.
    """
    escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    stream = f"BT /F1 24 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


def make_corrupt_pdf() -> bytes:
    """Bytes that claim to be a PDF but are not parseable."""
    return b"%PDF-1.4\n" + zlib.compress(b"not really a pdf") + b"garbage"


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "test.db",
        max_file_bytes=64 * 1024,
        max_doc_chars=10_000,
        history_limit=25,
    )


@pytest.fixture()
def fake_analyzer() -> FakeAnalyzer:
    return FakeAnalyzer()


@pytest.fixture()
def store(test_settings: Settings) -> AnalysisStore:
    return AnalysisStore(test_settings.db_path)


@pytest.fixture()
def client(test_settings: Settings, fake_analyzer: FakeAnalyzer) -> TestClient:
    application = create_app(test_settings, analyzer=fake_analyzer)
    return TestClient(application)


def make_client(settings: Settings, analyzer: DocumentAnalyzer) -> TestClient:
    """Build a TestClient around an app with the given analyzer injected."""
    return TestClient(create_app(settings, analyzer=analyzer))
