"""EvalClient tests: parsing, retries, rate limits and malformed responses."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from lankatax_ai.eval.client import EvalClient
from lankatax_ai.eval.errors import EvalApiError, EvalRateLimitError

pytestmark = pytest.mark.unit


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "conversation_id": "conv-1",
        "answer": "The standard VAT rate is 18% [1].",
        "refused": False,
        "reason": None,
        "citations": [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "title": "Value Added Tax (VAT)",
                "url": "https://www.ird.gov.lk/vat",
                "snippet": "18%",
                "score": 0.91,
                "page_start": 1,
                "page_end": 2,
                "truncated": False,
            }
        ],
        "evidence": [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "content": "From 01.01.2024 18%",
                "score": 0.91,
                "title": "Value Added Tax (VAT)",
                "url": "https://www.ird.gov.lk/vat",
                "page_start": 1,
                "page_end": 2,
            }
        ],
        "usage": {"llm_calls": 2, "answer_chars": 34, "retrieved_chunks": 1},
        "timings": {"answer": 5},
        "follow_up_questions": ["When is VAT due?"],
        "conversation_title": "VAT rate",
    }
    return body | overrides


def _client(handler: Any, *, max_retries: int = 0) -> EvalClient:
    return EvalClient(
        "http://api.test",
        max_retries=max_retries,
        backoff_base=0.0,
        timeout=5.0,
        transport=httpx.MockTransport(handler),
    )


def _json(status: int, body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(status, json=body)


async def test_ask_parses_evidence_and_usage() -> None:
    client = _client(lambda request: _json(200, _body()))
    try:
        result = await client.ask("What is the VAT rate?")
    finally:
        await client.aclose()

    assert result.conversation_id == "conv-1"
    assert result.refused is False
    assert result.citations[0].title == "Value Added Tax (VAT)"
    assert result.evidence[0].content == "From 01.01.2024 18%"
    assert result.usage.retrieved_chunks == 1
    assert result.latency_ms >= 0
    assert result.raw["answer"].startswith("The standard VAT rate")


async def test_ask_requests_evidence_and_zero_temperature() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return _json(200, _body())

    client = _client(handler)
    try:
        await client.ask("What is the VAT rate?")
        await client.ask("And when is it due?", conversation_id="conv-9")
    finally:
        await client.aclose()

    assert payloads[0] == {
        "question": "What is the VAT rate?",
        "temperature": 0.0,
        "include_evidence": True,
    }
    assert payloads[1]["conversation_id"] == "conv-9"


async def test_a_retryable_status_is_retried() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return _json(503, {"code": "unavailable", "detail": "busy"})
        return _json(200, _body())

    client = _client(handler, max_retries=1)
    try:
        result = await client.ask("q")
    finally:
        await client.aclose()

    assert len(attempts) == 2
    assert result.answer.startswith("The standard VAT rate")


async def test_exhausted_rate_limiting_aborts_the_client() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _json(429, {"code": "rate_limited", "detail": "too many"})

    client = _client(handler, max_retries=1)
    try:
        with pytest.raises(EvalRateLimitError) as raised:
            await client.ask("q")
        assert "ASK_RATE_LIMIT" in str(raised.value)
        assert client.aborted is True

        with pytest.raises(EvalRateLimitError):
            await client.ask("q")
    finally:
        await client.aclose()

    assert len(calls) == 2


async def test_a_retryable_server_error_eventually_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json(502, {"code": "upstream_error", "detail": "provider down"})

    client = _client(handler, max_retries=0)
    try:
        with pytest.raises(EvalApiError) as raised:
            await client.ask("q")
    finally:
        await client.aclose()

    assert raised.value.status == 502
    assert raised.value.code == "upstream_error"
    assert client.aborted is False


async def test_a_client_error_is_not_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _json(400, {"code": "validation_error", "detail": "bad question"})

    client = _client(handler, max_retries=3)
    try:
        with pytest.raises(EvalApiError) as raised:
            await client.ask("q")
    finally:
        await client.aclose()

    assert len(calls) == 1
    assert raised.value.status == 400


async def test_malformed_json_raises_api_error() -> None:
    client = _client(lambda request: httpx.Response(200, text="<html>oops</html>"))
    try:
        with pytest.raises(EvalApiError) as raised:
            await client.ask("q")
    finally:
        await client.aclose()

    assert raised.value.code == "malformed_json"


async def test_a_missing_evidence_field_parses_as_empty() -> None:
    body = _body()
    body.pop("evidence")

    client = _client(lambda request: _json(200, body))
    try:
        result = await client.ask("q")
    finally:
        await client.aclose()

    assert result.evidence == []


async def test_health_reports_an_unreachable_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = _client(handler)
    try:
        with pytest.raises(EvalApiError) as raised:
            await client.health()
    finally:
        await client.aclose()

    assert raised.value.code == "unreachable"


async def test_health_rejects_a_failing_endpoint() -> None:
    client = _client(lambda request: _json(500, {"detail": "boom"}))
    try:
        with pytest.raises(EvalApiError):
            await client.health()
    finally:
        await client.aclose()


async def test_proxy_secret_is_sent_on_every_request() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("x-lankatax-proxy-secret"))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json=_body())

    async with EvalClient(
        "http://api", transport=httpx.MockTransport(handler), proxy_secret="s3cret"
    ) as client:
        await client.health()
        await client.ask("VAT rate?")

    assert seen == ["s3cret", "s3cret"]


async def test_no_proxy_secret_header_by_default() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("x-lankatax-proxy-secret"))
        return httpx.Response(200, json=_body())

    async with EvalClient("http://api", transport=httpx.MockTransport(handler)) as client:
        await client.ask("VAT rate?")

    assert seen == [None]
