"""Tests for the Claude client wrapper.

The Anthropic SDK client is replaced by fakes; nothing here touches the
network or needs an API key.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx
import pytest

from app.analyzer import (
    AnalyzerConfigurationError,
    AnalyzerRateLimitError,
    AnalyzerResponseError,
    AnalyzerUnavailableError,
    ClaudeAnalyzer,
    build_user_prompt,
)

GOOD_PAYLOAD = {
    "summary": "A short design document about caching.",
    "key_points": ["Caching reduces latency.", "Invalidation is the hard part."],
    "sentiment": "neutral",
    "tone": "technical",
    "action_items": ["Prototype the cache layer."],
}


def make_response(text: str, stop_reason: str = "end_turn") -> Any:
    """Build a stand-in for an `anthropic.types.Message`."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
    )


def make_sdk_client(create: Any) -> anthropic.Anthropic:
    """Wrap a `messages.create` callable in a fake Anthropic client."""
    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    return cast(anthropic.Anthropic, fake)


def _http_pair(status_code: int) -> tuple[httpx.Request, httpx.Response]:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return request, httpx.Response(status_code, request=request)


def rate_limit_error() -> anthropic.RateLimitError:
    _, response = _http_pair(429)
    return anthropic.RateLimitError("rate limited", response=response, body=None)


def server_error() -> anthropic.InternalServerError:
    _, response = _http_pair(500)
    return anthropic.InternalServerError("server error", response=response, body=None)


def bad_request_error() -> anthropic.BadRequestError:
    _, response = _http_pair(400)
    return anthropic.BadRequestError("bad request", response=response, body=None)


def connection_error() -> anthropic.APIConnectionError:
    request, _ = _http_pair(0)
    return anthropic.APIConnectionError(request=request)


def analyzer_with(create: Any, **kwargs: Any) -> ClaudeAnalyzer:
    return ClaudeAnalyzer(client=make_sdk_client(create), sleep=lambda _: None, **kwargs)


class TestSuccessPath:
    def test_parses_structured_json(self):
        captured: dict[str, Any] = {}

        def create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return make_response(json.dumps(GOOD_PAYLOAD))

        result = analyzer_with(create).analyze("Some document text", "design.txt")

        assert result.summary == GOOD_PAYLOAD["summary"]
        assert result.sentiment == "neutral"
        assert result.action_items == ["Prototype the cache layer."]
        # The request carried the document and filename to the model.
        assert "Some document text" in captured["messages"][0]["content"]
        assert "design.txt" in captured["messages"][0]["content"]
        assert captured["system"]  # structured-output instructions present

    def test_tolerates_markdown_code_fences(self):
        fenced = f"```json\n{json.dumps(GOOD_PAYLOAD)}\n```"
        result = analyzer_with(lambda **_: make_response(fenced)).analyze("text", "a.txt")
        assert result.summary == GOOD_PAYLOAD["summary"]

    def test_prompt_contains_document(self):
        prompt = build_user_prompt("Body of the doc", "notes.md")
        assert "Body of the doc" in prompt
        assert "notes.md" in prompt


class TestRetryBehavior:
    def test_recovers_after_rate_limit(self):
        attempts: list[int] = []
        sleeps: list[float] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            if len(attempts) < 3:
                raise rate_limit_error()
            return make_response(json.dumps(GOOD_PAYLOAD))

        analyzer = ClaudeAnalyzer(client=make_sdk_client(create), sleep=sleeps.append)
        result = analyzer.analyze("text", "a.txt")

        assert result.sentiment == "neutral"
        assert len(attempts) == 3
        assert len(sleeps) == 2
        # Exponential backoff: second delay should not be shorter than base.
        assert all(delay > 0 for delay in sleeps)

    def test_rate_limit_exhausts_retries(self):
        attempts: list[int] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            raise rate_limit_error()

        with pytest.raises(AnalyzerRateLimitError):
            analyzer_with(create, max_attempts=3).analyze("text", "a.txt")
        assert len(attempts) == 3

    def test_server_errors_are_retried(self):
        attempts: list[int] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            raise server_error()

        with pytest.raises(AnalyzerUnavailableError):
            analyzer_with(create, max_attempts=2).analyze("text", "a.txt")
        assert len(attempts) == 2

    def test_connection_errors_are_retried(self):
        attempts: list[int] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            raise connection_error()

        with pytest.raises(AnalyzerUnavailableError):
            analyzer_with(create, max_attempts=2).analyze("text", "a.txt")
        assert len(attempts) == 2

    def test_client_errors_fail_fast(self):
        attempts: list[int] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            raise bad_request_error()

        with pytest.raises(AnalyzerResponseError):
            analyzer_with(create, max_attempts=3).analyze("text", "a.txt")
        assert len(attempts) == 1  # no retry for 4xx


class TestResponseValidation:
    def test_invalid_json_rejected(self):
        analyzer = analyzer_with(lambda **_: make_response("this is not json"))
        with pytest.raises(AnalyzerResponseError, match="valid JSON"):
            analyzer.analyze("text", "a.txt")

    def test_schema_mismatch_rejected(self):
        bad = json.dumps({"summary": "ok"})  # missing required fields
        analyzer = analyzer_with(lambda **_: make_response(bad))
        with pytest.raises(AnalyzerResponseError, match="schema"):
            analyzer.analyze("text", "a.txt")

    def test_invalid_sentiment_rejected(self):
        payload = dict(GOOD_PAYLOAD, sentiment="ecstatic")
        analyzer = analyzer_with(lambda **_: make_response(json.dumps(payload)))
        with pytest.raises(AnalyzerResponseError):
            analyzer.analyze("text", "a.txt")

    def test_refusal_stop_reason(self):
        analyzer = analyzer_with(lambda **_: make_response("", stop_reason="refusal"))
        with pytest.raises(AnalyzerResponseError, match="declined"):
            analyzer.analyze("text", "a.txt")

    def test_truncated_response(self):
        analyzer = analyzer_with(
            lambda **_: make_response("{\"summ", stop_reason="max_tokens")
        )
        with pytest.raises(AnalyzerResponseError, match="truncated"):
            analyzer.analyze("text", "a.txt")

    def test_no_text_content(self):
        response = SimpleNamespace(stop_reason="end_turn", content=[])
        analyzer = analyzer_with(lambda **_: response)
        with pytest.raises(AnalyzerResponseError, match="no text"):
            analyzer.analyze("text", "a.txt")


class TestInvalidOutputRetry:
    """Invalid model output gets one corrective follow-up, within max_attempts."""

    @staticmethod
    def scripted(*replies: Any) -> tuple[Any, list[list[dict[str, Any]]]]:
        """A fake `create` that plays back replies and records each request's messages."""
        queue = list(replies)
        requests: list[list[dict[str, Any]]] = []

        def create(**kwargs: Any) -> Any:
            requests.append(list(kwargs["messages"]))
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return make_response(reply)

        return create, requests

    def test_bad_json_then_good_json_succeeds(self):
        create, requests = self.scripted("this is not json", json.dumps(GOOD_PAYLOAD))
        sleeps: list[float] = []
        analyzer = ClaudeAnalyzer(client=make_sdk_client(create), sleep=sleeps.append)

        result = analyzer.analyze("Some document text", "a.txt")

        assert result.summary == GOOD_PAYLOAD["summary"]
        assert len(requests) == 2
        original, bad_reply, correction = requests[1]
        assert original == requests[0][0]
        assert bad_reply["role"] == "assistant"
        assert bad_reply["content"][0].text == "this is not json"
        assert correction["role"] == "user"
        assert "Expecting value: line 1 column 1" in correction["content"]
        assert sleeps == []  # nothing is overloaded, so there is nothing to wait for

    def test_schema_error_is_sent_back_to_the_model(self):
        bad = json.dumps(dict(GOOD_PAYLOAD, sentiment="ecstatic"))
        create, requests = self.scripted(bad, json.dumps(GOOD_PAYLOAD))

        assert analyzer_with(create).analyze("text", "a.txt").sentiment == "neutral"
        correction = requests[1][-1]["content"]
        assert "sentiment" in correction
        assert "'positive', 'neutral', 'negative' or 'mixed'" in correction

    def test_bad_twice_fails(self):
        create, requests = self.scripted("nope", "still nope", json.dumps(GOOD_PAYLOAD))
        with pytest.raises(AnalyzerResponseError, match="valid JSON"):
            analyzer_with(create, max_attempts=3).analyze("text", "a.txt")
        assert len(requests) == 2  # one correction only, even with an attempt left

    def test_correction_counts_towards_max_attempts(self):
        create, requests = self.scripted("nope", json.dumps(GOOD_PAYLOAD))
        with pytest.raises(AnalyzerResponseError, match="valid JSON"):
            analyzer_with(create, max_attempts=1).analyze("text", "a.txt")
        assert len(requests) == 1

    def test_transient_error_and_correction_share_the_budget(self):
        create, requests = self.scripted(rate_limit_error(), "nope", json.dumps(GOOD_PAYLOAD))
        result = analyzer_with(create, max_attempts=3).analyze("text", "a.txt")
        assert result.sentiment == "neutral"
        assert [len(messages) for messages in requests] == [1, 1, 3]

    def test_correction_survives_a_transient_error(self):
        create, requests = self.scripted("nope", server_error(), json.dumps(GOOD_PAYLOAD))
        result = analyzer_with(create, max_attempts=3).analyze("text", "a.txt")
        assert result.sentiment == "neutral"
        assert [len(messages) for messages in requests] == [1, 3, 3]

    def test_blank_reply_is_not_echoed_back(self):
        # The API rejects empty text blocks, so only the correction is added.
        create, requests = self.scripted("", json.dumps(GOOD_PAYLOAD))
        analyzer_with(create).analyze("text", "a.txt")
        assert [message["role"] for message in requests[1]] == ["user", "user"]

    @pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
    def test_refusal_and_truncation_are_not_retried(self, stop_reason: str):
        attempts: list[int] = []

        def create(**_: Any) -> Any:
            attempts.append(1)
            return make_response("{", stop_reason=stop_reason)

        with pytest.raises(AnalyzerResponseError):
            analyzer_with(create).analyze("text", "a.txt")
        assert len(attempts) == 1


class TestConfiguration:
    def test_missing_credentials_surface_cleanly(self, monkeypatch: pytest.MonkeyPatch):
        def raise_missing_key(*args: Any, **kwargs: Any) -> Any:
            raise anthropic.AnthropicError("The api_key client option must be set")

        monkeypatch.setattr(anthropic, "Anthropic", raise_missing_key)
        analyzer = ClaudeAnalyzer()  # no client injected -> lazy construction fails
        with pytest.raises(AnalyzerConfigurationError, match="ANTHROPIC_API_KEY"):
            analyzer.analyze("text", "a.txt")

    def test_missing_credentials_reported_at_request_time(self):
        # Newer SDK versions build a client without a key and fail on first use.
        def create(**_: Any) -> Any:
            raise TypeError('"Could not resolve authentication method. Expected one of ..."')

        with pytest.raises(AnalyzerConfigurationError, match="ANTHROPIC_API_KEY"):
            analyzer_with(create).analyze("text", "a.txt")

    def test_other_type_errors_are_not_hidden(self):
        def create(**_: Any) -> Any:
            raise TypeError("unexpected keyword argument")

        with pytest.raises(TypeError, match="unexpected keyword"):
            analyzer_with(create).analyze("text", "a.txt")
