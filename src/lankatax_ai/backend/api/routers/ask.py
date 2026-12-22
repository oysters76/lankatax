"""Answer tax questions with retrieval-augmented generation.

The endpoints are public; anonymous callers are rate limited per client address.
``/ask`` returns the answer as JSON; ``/ask/stream`` sends the same answer as the
last of a series of Server-Sent Events, after one event per real graph stage.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import AsyncIterator
from datetime import date
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from lankatax_ai.backend.api.client_ip import (
    CLIENT_IP_HEADER,
    PROXY_SECRET_HEADER,
    is_verified_proxy,
    resolve_client_ip,
)
from lankatax_ai.backend.api.deps import ApiDepsDep
from lankatax_ai.backend.api.errors import STATUS_BY_SERVICE_CODE, ApiError
from lankatax_ai.backend.api.schemas import (
    AskRequestSchema,
    AskResponse,
    AskUsageSchema,
    CitationSchema,
    EvidenceSchema,
)
from lankatax_ai.backend.api.utils import link
from lankatax_ai.backend.chat.progress import ProgressEvent
from lankatax_ai.backend.config import settings
from lankatax_ai.backend.services.ask import AskOptions, AskOutcome, AskRequest
from lankatax_ai.backend.services.ask import ask as run_ask
from lankatax_ai.backend.services.errors import ServiceError

router = APIRouter(tags=["ask"])

logger = logging.getLogger(__name__)

# no-transform: stops proxies and compression middleware from buffering events.
_SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


def _response(
    request: Request, outcome: AskOutcome, *, include_evidence: bool = False
) -> AskResponse:
    return AskResponse(
        conversation_id=outcome.conversation_id,
        answer=outcome.answer,
        refused=outcome.refused,
        reason=outcome.reason.value if outcome.reason is not None else None,
        evidence=(
            [
                EvidenceSchema(
                    chunk_id=UUID(str(result.chunk_id)),
                    document_id=UUID(str(result.document_id)),
                    content=result.content,
                    score=result.score,
                    title=str(result.metadata.get("document_title") or "Untitled"),
                    url=_metadata_url(result.metadata),
                    page_start=_page_number(result.metadata.get("page_start")),
                    page_end=_page_number(result.metadata.get("page_end")),
                    published_at=_published_at(result.metadata.get("published_at")),
                )
                for result in outcome.retrieved
            ]
            if include_evidence
            else None
        ),
        citations=[
            CitationSchema(
                chunk_id=UUID(citation.chunk_id),
                document_id=UUID(citation.document_id),
                title=citation.title,
                url=citation.url,
                snippet=citation.snippet,
                score=citation.score,
                page_start=citation.page_start,
                page_end=citation.page_end,
                published_at=citation.published_at,
                truncated=citation.truncated,
            )
            for citation in outcome.citations
        ],
        usage=AskUsageSchema(
            llm_calls=outcome.usage.llm_calls,
            answer_chars=outcome.usage.answer_chars,
            retrieved_chunks=outcome.usage.retrieved_chunks,
        ),
        timings=outcome.timings,
        follow_up_questions=list(outcome.follow_up_questions),
        conversation_title=outcome.conversation_title,
        links={
            "self": link(request, "ask", method="POST", title="Ask a tax question"),
            "search": link(request, "search", method="POST", title="Search the tax corpus"),
            "api_root": link(request, "api_root"),
        },
    )


def _page_number(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _published_at(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _metadata_url(metadata: dict[str, object]) -> str | None:
    value = metadata.get("url") or metadata.get("from_url")
    return value if isinstance(value, str) else None


@router.post(
    "/api/v1/ask",
    response_model=AskResponse,
    summary="Ask a tax question",
)
async def ask(
    request: Request,
    payload: AskRequestSchema,
    deps: ApiDepsDep,
) -> AskResponse:
    outcome = await run_ask(_ask_request(request, payload), deps=deps.ask)
    return _response(request, outcome, include_evidence=payload.include_evidence)


@router.post(
    "/api/v1/ask/stream",
    summary="Ask a tax question, with live progress",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "Server-Sent Events: `stage` events as each step starts and "
                "finishes, then one `answer` event with the same body as "
                "`POST /api/v1/ask`, or one `error` event."
            ),
            "content": {"text/event-stream": {}},
        }
    },
)
async def ask_stream(
    request: Request,
    payload: AskRequestSchema,
    deps: ApiDepsDep,
) -> StreamingResponse:
    queue: asyncio.Queue[ProgressEvent] = asyncio.Queue()
    task = asyncio.create_task(
        run_ask(_ask_request(request, payload), deps=deps.ask, progress=queue.put_nowait)
    )
    # Hold the response until the run either reports its first stage or ends.
    # Quota, validation and busy errors happen before any stage, so they still
    # reach the client as ordinary JSON errors with their real status code.
    first = await _next_event(queue, task)
    if first is None and task.exception() is not None:
        await task  # re-raises into the API error handlers

    async def events() -> AsyncIterator[str]:
        try:
            event = first
            while event is not None:
                yield _sse("stage", dataclasses.asdict(event))
                event = await _next_event(queue, task)
            try:
                outcome = task.result()
            except ServiceError as error:
                yield _sse(
                    "error",
                    {
                        "status": STATUS_BY_SERVICE_CODE.get(error.code, 500),
                        "code": error.code,
                        "detail": str(error),
                    },
                )
                return
            except Exception:
                logger.exception("Streaming ask failed")
                yield _sse(
                    "error",
                    {"status": 500, "code": "internal_error", "detail": "Internal server error"},
                )
                return
            body = _response(request, outcome, include_evidence=payload.include_evidence)
            yield _sse("answer", body.model_dump(mode="json"))
        finally:
            # The client went away (or we are done): never leave the run behind.
            if not task.done():
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers=_SSE_HEADERS)


async def _next_event(
    queue: asyncio.Queue[ProgressEvent], task: asyncio.Task[AskOutcome]
) -> ProgressEvent | None:
    """The next progress event, or None once the run has ended and none remain."""
    if not queue.empty():
        return queue.get_nowait()
    if task.done():
        return None
    getter = asyncio.ensure_future(queue.get())
    try:
        await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not getter.done():
            getter.cancel()
    if getter.done() and not getter.cancelled():
        return getter.result()
    return queue.get_nowait() if not queue.empty() else None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _ask_request(request: Request, payload: AskRequestSchema) -> AskRequest:
    """Proxy check, client identity and options, shared by both ask routes."""
    secret = settings.ask_proxy_secret
    from_proxy = is_verified_proxy(
        request.headers.get(PROXY_SECRET_HEADER),
        secret.get_secret_value() if secret is not None else None,
    )
    if settings.ask_require_proxy_secret and not from_proxy:
        raise ApiError(
            status_code=403,
            code="forbidden",
            detail="Ask through the LankaTax web app",
        )
    client_key = resolve_client_ip(
        request.client.host if request.client is not None else None,
        request.headers.get("x-forwarded-for"),
        settings.ask_trusted_proxies.split(","),
        proxy_client_ip=request.headers.get(CLIENT_IP_HEADER) if from_proxy else None,
    )
    options = (
        AskOptions(temperature=payload.temperature)
        if payload.temperature is not None
        else AskOptions()
    )
    return AskRequest(
        question=payload.question,
        conversation_id=(str(payload.conversation_id) if payload.conversation_id else None),
        fingerprint=client_key,
        options=options,
    )
