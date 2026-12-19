"""Answer tax questions with retrieval-augmented generation.

The endpoint is public; anonymous callers are rate limited per client address.
"""

from __future__ import annotations

from datetime import date
from uuid import UUID

from fastapi import APIRouter, Request

from lankatax_ai.backend.api.client_ip import (
    CLIENT_IP_HEADER,
    PROXY_SECRET_HEADER,
    is_verified_proxy,
    resolve_client_ip,
)
from lankatax_ai.backend.api.deps import ApiDepsDep
from lankatax_ai.backend.api.errors import ApiError
from lankatax_ai.backend.api.schemas import (
    AskRequestSchema,
    AskResponse,
    AskUsageSchema,
    CitationSchema,
    EvidenceSchema,
)
from lankatax_ai.backend.api.utils import link
from lankatax_ai.backend.config import settings
from lankatax_ai.backend.services.ask import AskOptions, AskOutcome, AskRequest
from lankatax_ai.backend.services.ask import ask as run_ask

router = APIRouter(tags=["ask"])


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
    outcome = await run_ask(
        AskRequest(
            question=payload.question,
            conversation_id=(str(payload.conversation_id) if payload.conversation_id else None),
            fingerprint=client_key,
            options=options,
        ),
        deps=deps.ask,
    )
    return _response(request, outcome, include_evidence=payload.include_evidence)
