"""Async HTTP client for the public ``/api/v1/ask`` endpoint."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Self

import httpx

from lankatax_ai.eval.errors import EvalApiError, EvalRateLimitError
from lankatax_ai.eval.types import AskResult

__all__ = ["RATE_LIMIT_HINT", "EvalClient"]

RATE_LIMIT_HINT = (
    "The API rate-limited the evaluation. Raise ASK_RATE_LIMIT_* for a dedicated "
    "eval API process and rerun; the default 5/min window cannot run 44 asks "
    "without throttling."
)

# Matches lankatax_ai.backend.api.client_ip.PROXY_SECRET_HEADER.
PROXY_SECRET_HEADER = "X-LankaTax-Proxy-Secret"

_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_BACKOFF_SECONDS = 8.0
_MAX_RETRY_AFTER_SECONDS = 10.0


class EvalClient:
    """One connection pool for a whole sweep, with bounded retries."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 180.0,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
        proxy_secret: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, max_retries)
        self._backoff_base = max(0.0, backoff_base)
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers={PROXY_SECRET_HEADER: proxy_secret} if proxy_secret else None,
        )
        self.aborted = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def health(self) -> None:
        """Fail fast when the API is not reachable."""
        try:
            response = await self._http.get("/health")
        except httpx.HTTPError as error:
            raise EvalApiError(None, "unreachable", f"{self.base_url}/health: {error}") from error
        if response.status_code >= 400:
            raise EvalApiError(response.status_code, "health_failed", response.text[:400])

    async def ask(self, question: str, *, conversation_id: str | None = None) -> AskResult:
        """Ask one question and parse the response into :class:`AskResult`."""
        if self.aborted:
            raise EvalRateLimitError(RATE_LIMIT_HINT)

        payload: dict[str, Any] = {
            "question": question,
            "temperature": 0.0,
            "include_evidence": True,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id

        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = await self._http.post("/api/v1/ask", json=payload)
            except httpx.TransportError as error:
                if attempt >= self.max_retries:
                    raise EvalApiError(None, "transport_error", str(error)) from error
                await self._sleep(attempt, None)
                continue

            latency_ms = int((time.perf_counter() - started) * 1000)
            if response.status_code in _RETRY_STATUSES:
                if attempt >= self.max_retries:
                    self._raise_retryable(response)
                await self._sleep(attempt, response.headers.get("retry-after"))
                continue
            if response.status_code >= 400:
                code, detail = _error_body(response)
                raise EvalApiError(response.status_code, code, detail)
            return _parse(response, latency_ms)

        raise EvalApiError(None, "retries_exhausted", "unreachable retry state")

    def _raise_retryable(self, response: httpx.Response) -> None:
        if response.status_code == 429:
            self.aborted = True
            raise EvalRateLimitError(RATE_LIMIT_HINT)
        code, detail = _error_body(response)
        raise EvalApiError(response.status_code, code, detail)

    async def _sleep(self, attempt: int, retry_after: str | None) -> None:
        delay = min(_MAX_BACKOFF_SECONDS, self._backoff_base * (2**attempt))
        if retry_after:
            try:
                delay = min(_MAX_RETRY_AFTER_SECONDS, max(delay, float(retry_after)))
            except ValueError:
                pass
        if delay > 0:
            await asyncio.sleep(delay + random.uniform(0, delay * 0.1))


def _error_body(response: httpx.Response) -> tuple[str, str]:
    try:
        body = response.json()
    except ValueError:
        return "http_error", response.text[:400]
    if isinstance(body, dict):
        code = str(body.get("code") or "http_error")
        detail = str(body.get("detail") or response.text[:400])
        return code, detail
    return "http_error", response.text[:400]


def _parse(response: httpx.Response, latency_ms: int) -> AskResult:
    try:
        body = response.json()
    except ValueError as error:
        raise EvalApiError(response.status_code, "malformed_json", response.text[:400]) from error
    if not isinstance(body, dict):
        raise EvalApiError(response.status_code, "malformed_json", "expected a JSON object")

    evidence = body.get("evidence")
    payload = {
        **body,
        "evidence": evidence if isinstance(evidence, list) else [],
        "latency_ms": latency_ms,
        "raw": body,
    }
    try:
        return AskResult.model_validate(payload)
    except ValueError as error:
        raise EvalApiError(response.status_code, "malformed_response", str(error)) from error
