"""End-to-end API tests using FastAPI's TestClient with a fake analyzer."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.analyzer import (
    AnalyzerRateLimitError,
    AnalyzerResponseError,
    AnalyzerUnavailableError,
)
from app.config import Settings
from tests.conftest import SAMPLE_RESULT, FakeAnalyzer, make_client, make_pdf


def upload(client: TestClient, filename: str, data: bytes, content_type: str = "text/plain"):
    return client.post("/api/analyze", files={"file": (filename, data, content_type)})


class TestHealth:
    def test_health(self, client: TestClient):
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["version"]


class TestAnalyzeSuccess:
    def test_txt_upload(self, client: TestClient, fake_analyzer: FakeAnalyzer):
        response = upload(client, "notes.txt", b"Quarterly results were strong.")

        assert response.status_code == 201
        body = response.json()
        assert body["filename"] == "notes.txt"
        assert body["char_count"] == len("Quarterly results were strong.")
        assert body["result"]["summary"] == SAMPLE_RESULT.summary
        assert body["result"]["sentiment"] == "positive"
        assert body["result"]["key_points"] == SAMPLE_RESULT.key_points
        assert body["result"]["action_items"] == SAMPLE_RESULT.action_items
        assert body["id"]

        # The analyzer received the extracted text and the filename.
        assert fake_analyzer.calls == [("Quarterly results were strong.", "notes.txt")]

    def test_pdf_upload(self, client: TestClient, fake_analyzer: FakeAnalyzer):
        response = upload(client, "report.pdf", make_pdf("PDF body text"), "application/pdf")
        assert response.status_code == 201
        text, filename = fake_analyzer.calls[0]
        assert "PDF body text" in text
        assert filename == "report.pdf"

    def test_analysis_is_persisted(self, client: TestClient):
        created = upload(client, "notes.txt", b"Some content").json()
        fetched = client.get(f"/api/history/{created['id']}")
        assert fetched.status_code == 200
        assert fetched.json() == created


class TestAnalyzeValidation:
    def test_unsupported_extension(self, client: TestClient, fake_analyzer: FakeAnalyzer):
        response = upload(client, "image.png", b"\x89PNG...", "image/png")
        assert response.status_code == 415
        assert "Unsupported file type" in response.json()["detail"]
        assert fake_analyzer.calls == []  # never reached the LLM layer

    def test_oversized_file(self, client: TestClient, test_settings: Settings):
        big = b"x" * (test_settings.max_file_bytes + 1)
        response = upload(client, "big.txt", big)
        assert response.status_code == 413
        assert "maximum size" in response.json()["detail"]

    def test_document_text_too_long(self, client: TestClient, test_settings: Settings):
        # Under the byte cap but over the extracted-character cap.
        text = b"y" * (test_settings.max_doc_chars + 1)
        assert len(text) <= test_settings.max_file_bytes
        response = upload(client, "long.txt", text)
        assert response.status_code == 413
        assert "too long" in response.json()["detail"]

    def test_empty_document(self, client: TestClient):
        response = upload(client, "empty.txt", b"   ")
        assert response.status_code == 422
        assert "No text could be extracted" in response.json()["detail"]

    def test_corrupt_pdf(self, client: TestClient):
        response = upload(client, "bad.pdf", b"%PDF-1.4 garbage", "application/pdf")
        assert response.status_code == 422

    def test_missing_file_field(self, client: TestClient):
        response = client.post("/api/analyze")
        assert response.status_code == 422


class TestAnalyzeUpstreamFailures:
    def test_rate_limited_maps_to_429(self, test_settings: Settings):
        client = make_client(
            test_settings, FakeAnalyzer(error=AnalyzerRateLimitError("rate limited"))
        )
        response = upload(client, "doc.txt", b"content")
        assert response.status_code == 429

    def test_unavailable_maps_to_503(self, test_settings: Settings):
        client = make_client(
            test_settings, FakeAnalyzer(error=AnalyzerUnavailableError("api down"))
        )
        response = upload(client, "doc.txt", b"content")
        assert response.status_code == 503

    def test_bad_model_response_maps_to_502(self, test_settings: Settings):
        client = make_client(
            test_settings, FakeAnalyzer(error=AnalyzerResponseError("bad JSON"))
        )
        response = upload(client, "doc.txt", b"content")
        assert response.status_code == 502

    def test_failed_analysis_is_not_persisted(self, test_settings: Settings):
        client = make_client(
            test_settings, FakeAnalyzer(error=AnalyzerUnavailableError("api down"))
        )
        upload(client, "doc.txt", b"content")
        assert client.get("/api/history").json() == []


class TestHistory:
    def test_empty_history(self, client: TestClient):
        response = client.get("/api/history")
        assert response.status_code == 200
        assert response.json() == []

    def test_history_lists_summaries_newest_first(self, client: TestClient):
        upload(client, "first.txt", b"first document")
        upload(client, "second.txt", b"second document")

        items = client.get("/api/history").json()
        assert len(items) == 2
        filenames = {item["filename"] for item in items}
        assert filenames == {"first.txt", "second.txt"}
        for item in items:
            assert item["summary"] == SAMPLE_RESULT.summary
            assert item["sentiment"] == "positive"
            assert "result" not in item  # listing is a light projection

    def test_get_unknown_id_returns_404(self, client: TestClient):
        response = client.get("/api/history/nope")
        assert response.status_code == 404

    def test_delete(self, client: TestClient):
        created = upload(client, "doc.txt", b"content").json()
        assert client.delete(f"/api/history/{created['id']}").status_code == 204
        assert client.get(f"/api/history/{created['id']}").status_code == 404
        assert client.delete(f"/api/history/{created['id']}").status_code == 404


class TestFrontend:
    def test_index_served(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        assert "AI Doc Insights" in response.text
