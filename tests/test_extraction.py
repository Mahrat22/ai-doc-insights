"""Tests for grounded field extraction, offline with a mocked Anthropic client."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.analyzer import AnalyzerRateLimitError, AnalyzerResponseError
from app.config import Settings
from app.extraction import extract_verified_fields, quote_in_document
from app.main import create_app
from app.schemas import FieldSpec
from tests.conftest import make_pdf
from tests.test_analyzer import analyzer_with, make_response

REPORT = """\
Northfield Test Clinic - Visit note
Patient ID: TEST-001
Diagnosis: Type 2
   diabetes mellitus
Medication: Metformin 500 mg twice daily
"""

SPECS = [
    {"name": "diagnosis", "description": "Main diagnosis"},
    {"name": "medication", "description": "Prescribed medication and dose"},
    {"name": "allergies", "description": "Known allergies"},
]

DIAGNOSIS = {
    "name": "diagnosis",
    "value": "Type 2 diabetes mellitus",
    "evidence": "Diagnosis: Type 2 diabetes mellitus",
}
MEDICATION = {
    "name": "medication",
    "value": "Metformin 500 mg",
    "evidence": "Metformin 500 mg twice daily",
}
NO_ALLERGIES = {"name": "allergies", "value": None, "evidence": None}


def reply(*fields: dict[str, Any]) -> str:
    return json.dumps({"fields": list(fields)})


class ScriptedModel:
    """A mocked `messages.create` that plays back replies and records requests."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return make_response(self.replies.pop(0))


def extract(model: ScriptedModel, text: str = REPORT) -> dict[str, Any]:
    specs = [FieldSpec(**spec) for spec in SPECS]
    results = extract_verified_fields(analyzer_with(model), text, "visit.txt", specs)
    return {field.name: field for field in results}


def post(settings: Settings, model: Any, fields: str, data: bytes = REPORT.encode(), **kw: Any):
    client = TestClient(create_app(settings, extractor=analyzer_with(model)))
    name = kw.get("filename", "visit.txt")
    return client.post("/api/extract", files={"file": (name, data)}, data={"fields": fields})


class TestQuoteMatching:
    def test_ignores_case_and_whitespace(self):
        assert quote_in_document("DIAGNOSIS:  type 2\ndiabetes", REPORT)

    def test_different_wording_does_not_match(self):
        assert not quote_in_document("Diagnosis: Type 1 diabetes mellitus", REPORT)

    @pytest.mark.parametrize("quote", ["", "   ", "\n"])
    def test_blank_quote_never_matches(self, quote: str):
        assert not quote_in_document(quote, REPORT)

    @pytest.mark.parametrize(
        ("quote", "text"),
        [
            ("5 mg", "Dose: 25 mg"),
            ("5 mg", "Dose: 2.5 mg"),
            ("5 mg", "Dos: 2,5 mg"),
            ("Dose: 2", "Dose: 2.5 mg"),
            ("Dose: 2", "Dose: 25 mg"),
            ("diabetes", "Assessment: prediabetes"),
        ],
    )
    def test_quote_may_not_cut_a_word_or_number(self, quote: str, text: str):
        assert not quote_in_document(quote, text)

    def test_later_whole_match_is_still_found(self):
        assert quote_in_document("5 mg", "Reduced from 25 mg to 5 mg.")

    def test_punctuation_is_matched_literally(self):
        assert quote_in_document("(BP 120/80).", "Normal (BP 120/80). Review")
        assert not quote_in_document("a.c", "abc")


class TestVerification:
    def test_real_quotes_are_verified(self):
        fields = extract(ScriptedModel(reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES)))
        assert fields["diagnosis"].status == "verified"  # quote spans a line break
        assert fields["medication"].status == "verified"
        assert fields["medication"].value == "Metformin 500 mg"

    def test_invented_quote_is_unverified(self):
        invented = {
            "name": "allergies",
            "value": "Penicillin",
            "evidence": "Allergies: Penicillin (rash)",
        }
        fields = extract(ScriptedModel(reply(DIAGNOSIS, MEDICATION, invented)))
        assert fields["allergies"].status == "unverified"
        # The answer is flagged, not hidden, so a person can review it.
        assert fields["allergies"].value == "Penicillin"
        assert fields["allergies"].evidence == "Allergies: Penicillin (rash)"
        assert fields["diagnosis"].status == "verified"

    @pytest.mark.parametrize("evidence", [None, "", "  "])
    def test_value_without_a_quote_is_unverified(self, evidence: str | None):
        bare = {**DIAGNOSIS, "evidence": evidence}
        fields = extract(ScriptedModel(reply(bare, MEDICATION, NO_ALLERGIES)))
        assert fields["diagnosis"].status == "unverified"

    def test_null_value_is_unverified_even_with_a_real_quote(self):
        quoted_null = {**NO_ALLERGIES, "evidence": "Patient ID: TEST-001"}
        fields = extract(ScriptedModel(reply(DIAGNOSIS, MEDICATION, quoted_null)))
        assert fields["allergies"].value is None
        assert fields["allergies"].status == "unverified"

    def test_known_limit_misread_value_with_a_real_quote_is_verified(self):
        """Documents the limit: only the quote is checked, not how it was read."""
        misread = {**MEDICATION, "value": "Metformin 5000 mg"}
        fields = extract(ScriptedModel(reply(DIAGNOSIS, misread, NO_ALLERGIES)))
        assert fields["medication"].status == "verified"


class TestModelOutputValidation:
    def test_request_carries_document_and_fields(self):
        model = ScriptedModel(reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES))
        extract(model)
        prompt = model.requests[0]["messages"][0]["content"]
        assert REPORT in prompt
        assert "Prescribed medication and dose" in prompt
        assert "evidence" in model.requests[0]["system"]

    def test_fields_come_back_in_requested_order(self):
        fields = extract(ScriptedModel(reply(NO_ALLERGIES, MEDICATION, DIAGNOSIS)))
        assert list(fields) == ["diagnosis", "medication", "allergies"]

    @pytest.mark.parametrize(
        "bad",
        [
            "not json",
            reply(DIAGNOSIS, MEDICATION),  # a field is missing
            reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES, DIAGNOSIS),  # duplicate
            reply(DIAGNOSIS, MEDICATION, {**NO_ALLERGIES, "name": "allergy"}),  # renamed
            reply(DIAGNOSIS, MEDICATION, {"name": "allergies"}),  # no explicit null
        ],
    )
    def test_unusable_reply_is_corrected_once(self, bad: str):
        model = ScriptedModel(bad, reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES))
        assert extract(model)["diagnosis"].status == "verified"
        assert len(model.requests) == 2

    def test_missing_field_is_named_in_the_correction(self):
        model = ScriptedModel(
            reply(DIAGNOSIS, MEDICATION), reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES)
        )
        extract(model)
        assert "allergies" in model.requests[1]["messages"][-1]["content"]

    def test_unusable_twice_fails(self):
        with pytest.raises(AnalyzerResponseError):
            extract(ScriptedModel("not json", reply(DIAGNOSIS)))


class TestExtractEndpoint:
    def test_success(self, test_settings: Settings):
        model = ScriptedModel(reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES))
        response = post(test_settings, model, json.dumps(SPECS))

        assert response.status_code == 200
        assert response.json() == {
            "filename": "visit.txt",
            "char_count": len(REPORT.strip()),
            "fields": [
                {**DIAGNOSIS, "status": "verified"},
                {**MEDICATION, "status": "verified"},
                {**NO_ALLERGIES, "status": "unverified"},
            ],
        }

    def test_pdf(self, test_settings: Settings):
        model = ScriptedModel(
            reply({"name": "patient", "value": "TEST-001", "evidence": "Patient ID: TEST-001"})
        )
        response = post(
            test_settings,
            model,
            json.dumps([{"name": "patient", "description": "Patient ID"}]),
            make_pdf("Patient ID: TEST-001"),
            filename="visit.pdf",
        )
        assert response.json()["fields"][0]["status"] == "verified"

    @pytest.mark.parametrize(
        ("fields", "problem"),
        [
            ("not json", "Invalid JSON"),
            ("[]", "at least 1 item"),
            ('[{"name": "a"}]', "0.description: Field required"),
            ('[{"name": " ", "description": "x"}]', "0.name"),
            (json.dumps([SPECS[0], SPECS[0]]), "must be unique"),
            (json.dumps([{"name": str(i), "description": "x"} for i in range(31)]), "at most 30"),
        ],
    )
    def test_invalid_field_spec(self, test_settings: Settings, fields: str, problem: str):
        model = ScriptedModel()
        response = post(test_settings, model, fields)
        assert response.status_code == 422
        assert problem in response.json()["detail"]
        assert model.requests == []  # rejected before spending a model call

    def test_missing_field_spec(self, test_settings: Settings):
        client = TestClient(create_app(test_settings, extractor=analyzer_with(ScriptedModel())))
        assert client.post("/api/extract", files={"file": ("a.txt", b"x")}).status_code == 422

    def test_document_checks_apply(self, test_settings: Settings):
        spec = json.dumps(SPECS)
        model = ScriptedModel()
        too_long = b"y" * (test_settings.max_doc_chars + 1)
        assert post(test_settings, model, spec, filename="scan.png").status_code == 415
        assert post(test_settings, model, spec, too_long).status_code == 413
        assert post(test_settings, model, spec, b"  ").status_code == 422
        assert model.requests == []

    def test_unusable_model_output_maps_to_502(self, test_settings: Settings):
        response = post(test_settings, ScriptedModel("no", "still no"), json.dumps(SPECS))
        assert response.status_code == 502

    def test_rate_limit_maps_to_429(self, test_settings: Settings):
        class RateLimited:
            def extract(self, *_: Any) -> Any:
                raise AnalyzerRateLimitError("rate limited")

        client = TestClient(create_app(test_settings, extractor=RateLimited()))
        response = client.post(
            "/api/extract",
            files={"file": ("a.txt", b"content")},
            data={"fields": json.dumps(SPECS)},
        )
        assert response.status_code == 429

    def test_extraction_is_not_stored(self, test_settings: Settings):
        model = ScriptedModel(reply(DIAGNOSIS, MEDICATION, NO_ALLERGIES))
        client = TestClient(create_app(test_settings, extractor=analyzer_with(model)))
        client.post(
            "/api/extract",
            files={"file": ("visit.txt", REPORT.encode())},
            data={"fields": json.dumps(SPECS)},
        )
        assert client.get("/api/history").json() == []
