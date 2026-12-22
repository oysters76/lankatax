"""The ask use case: rate limit, load memory, run the graph, persist the turn.

Everything external (LLM, retrieval, storage) arrives through ``AskDeps``; this
module owns only the flow and the transport-neutral outcome.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import nullcontext
from datetime import date

from lankatax_ai.backend.chat.progress import ProgressSink, reporting
from lankatax_ai.backend.config import settings
from lankatax_ai.backend.memory.types import Turn
from lankatax_ai.backend.rag.evidence import Evidence
from lankatax_ai.backend.rag.types import RetrievalResult
from lankatax_ai.backend.services.ask.metrics import record_ask
from lankatax_ai.backend.services.ask.snippet import make_snippet
from lankatax_ai.backend.services.ask.types import (
    AskDeps,
    AskOutcome,
    AskRequest,
    AskUsage,
    Citation,
)
from lankatax_ai.backend.services.errors import (
    GatewayTimeoutError,
    RateLimitError,
    ServiceError,
    UpstreamError,
    ValidationError,
)

__all__ = ["ask"]

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_ANONYMOUS = "anonymous"
_MAX_FOLLOW_UPS = 3
_MAX_FOLLOW_UP_CHARS = 120
_MAX_TITLE_CHARS = 80


async def ask(
    request: AskRequest,
    *,
    deps: AskDeps,
    progress: ProgressSink | None = None,
) -> AskOutcome:
    """Answer one question, persisting the exchange on success.

    ``progress`` receives a live event as each stage of the graph starts and
    finishes; it does not change the outcome.
    """
    question = request.question.strip()
    if not question:
        raise ValidationError("Question must not be empty")

    owner = request.requested_by or request.fingerprint or _ANONYMOUS
    # Quota first: it protects conversation lookups and the LLM, so even an
    # invalid conversation id costs the caller a request.
    await deps.rate_limiter.check(owner)

    conversation_id = request.conversation_id
    if conversation_id is None:
        conversation_id = await deps.conversation_store.create(fingerprint=owner)

    history = await deps.conversation_store.load(
        conversation_id, limit=request.options.memory_turns, owner=owner
    )

    graph = deps.graph_factory(request.options)
    initial: dict[str, object] = {
        "question": question,
        "conversation_id": conversation_id,
        "history": history,
        "attempts": 0,
        "usage": {},
        "timings": {},
    }
    if progress is not None:
        corpus_size = await _corpus_size(deps)
        if corpus_size:
            initial["corpus_size"] = corpus_size

    if deps.slots is not None and deps.slots.locked():
        raise RateLimitError(
            "The answer service is busy; retry shortly",
            retry_after=5,
        )

    try:
        async with asyncio.timeout(settings.ask_timeout_seconds):
            with reporting(progress) if progress is not None else nullcontext():
                if deps.slots is None:
                    state = dict(await graph.ainvoke(initial))
                else:
                    async with deps.slots:
                        state = dict(await graph.ainvoke(initial))
    except TimeoutError as error:
        raise GatewayTimeoutError("The answer took too long to generate") from error
    except ServiceError:
        raise
    except Exception as error:
        logger.exception("Ask graph failed")
        raise UpstreamError("The answer provider failed") from error

    refused = bool(state.get("refused"))
    answer = str(state.get("answer") or "")
    reason = state.get("reason")
    evidence = state.get("evidence")
    retrieved = tuple(evidence.chunks) if isinstance(evidence, Evidence) else ()
    guard = state.get("output_guard")
    markers = _cited_numbers(state)
    citations = () if refused else _resolve_citations(markers, retrieved, focus=question)
    if not refused:
        # The payload's citation list is compact, so the text must be too:
        # citations[n - 1] has to be the chunk that [n] refers to.
        answer = _renumber(answer, markers)

    logger.info(
        "ask.completed %s",
        json.dumps(
            {
                "question": question,
                "chunks": [
                    {
                        "n": number,
                        "chunk_id": str(chunk.chunk_id),
                        "title": chunk.metadata.get("document_title"),
                        "pages": [
                            chunk.metadata.get("page_start"),
                            chunk.metadata.get("page_end"),
                        ],
                        "score": round(chunk.score, 3),
                    }
                    for number, chunk in enumerate(retrieved, start=1)
                ],
                "markers": markers,
                "citations": [citation.chunk_id for citation in citations],
                "guard": {
                    "verdict": str(getattr(guard, "verdict", "")),
                    "reason": str(getattr(guard, "reason", "") or ""),
                    "unsupported": list(getattr(guard, "unsupported", ()) or ()),
                    "draft": (getattr(guard, "answer", "") or "")[:400],
                },
                "refused": refused,
                "reason": str(reason) if refused else None,
                "attempts": state.get("attempts", 0),
                "timings": state.get("timings") or {},
            },
            default=str,
        ),
    )

    outcome = AskOutcome(
        conversation_id=conversation_id,
        answer=answer,
        citations=citations,
        refused=refused,
        reason=reason if refused else None,
        usage=AskUsage(
            llm_calls=int((state.get("usage") or {}).get("llm_calls", 0)),
            answer_chars=len(answer),
            retrieved_chunks=len(retrieved),
        ),
        timings=dict(state.get("timings") or {}),
        follow_up_questions=_follow_up_questions(state.get("draft"), refused=refused),
        conversation_title=_conversation_title(state.get("draft"), refused=refused),
        retrieved=retrieved,
    )

    if not refused:
        await deps.conversation_store.append(
            conversation_id,
            [
                Turn(role="user", content=str(state.get("question") or question)),
                Turn(
                    role="assistant",
                    content=answer,
                    sources=tuple(_source(citation) for citation in citations),
                ),
            ],
            owner=owner,
        )

    record_ask(outcome)
    return outcome


async def _corpus_size(deps: AskDeps) -> int | None:
    """The searchable document count, or None; never fails the ask."""
    if deps.corpus_size is None:
        return None
    try:
        return await deps.corpus_size()
    except Exception:
        logger.warning("Corpus size lookup failed; progress omits it", exc_info=True)
        return None


def _follow_up_questions(draft: object, *, refused: bool) -> tuple[str, ...]:
    """Keep at most three distinct, reasonably short follow-up questions."""
    if refused or draft is None:
        return ()

    raw = getattr(draft, "follow_up_questions", None)
    if not isinstance(raw, (list, tuple)):
        return ()

    questions: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        question = " ".join(item.split())
        if not question or len(question) > _MAX_FOLLOW_UP_CHARS:
            continue
        key = question.casefold()
        if key in seen:
            continue
        seen.add(key)
        questions.append(question)
        if len(questions) == _MAX_FOLLOW_UPS:
            break

    return tuple(questions)


def _conversation_title(draft: object, *, refused: bool) -> str:
    """Return a short, single-line conversation title, or an empty string."""
    if refused or draft is None:
        return ""

    raw = getattr(draft, "conversation_title", "")
    if not isinstance(raw, str):
        return ""

    title = " ".join(raw.split())
    if len(title) >= 2 and title[0] == title[-1] and title[0] in "\"'":
        title = title[1:-1].strip()
    return title[:_MAX_TITLE_CHARS].rstrip()


def _resolve_citations(
    numbers: list[int],
    retrieved: tuple[RetrievalResult, ...],
    *,
    focus: str | None = None,
) -> tuple[Citation, ...]:
    seen: set[int] = set()
    citations: list[Citation] = []

    for number in numbers:
        if number in seen or not 1 <= number <= len(retrieved):
            continue
        result = retrieved[number - 1]
        snippet = make_snippet(result.content, focus=focus)
        citations.append(
            Citation(
                chunk_id=str(result.chunk_id),
                document_id=str(result.document_id),
                title=str(result.metadata.get("document_title") or "Untitled"),
                url=_metadata_url(result.metadata),
                snippet=snippet.text,
                score=result.score,
                page_start=_page_number(result.metadata.get("page_start")),
                page_end=_page_number(result.metadata.get("page_end")),
                published_at=_published_at(result.metadata.get("published_at")),
                truncated=snippet.truncated,
            )
        )
        seen.add(number)

    return tuple(citations)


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


def _cited_numbers(state: dict[str, object]) -> list[int]:
    """Citation markers in the final answer text, in order of first use.

    The answer text is the only source of truth: the output guard may retry or
    reject a draft, so any numbers the model declared separately could describe
    an answer that was never returned.
    """
    answer = str(state.get("answer") or "")
    numbers: list[int] = []
    for match in _CITATION_RE.findall(answer):
        number = int(match)
        if number not in numbers:
            numbers.append(number)
    return numbers


def _renumber(answer: str, numbers: list[int]) -> str:
    """Rewrite ``[n]`` markers to 1..k in the order they are listed."""
    mapping = {old: new for new, old in enumerate(numbers, start=1)}

    def replace(match: re.Match[str]) -> str:
        return f"[{mapping.get(int(match.group(1)), int(match.group(1)))}]"

    return _CITATION_RE.sub(replace, answer)


def _source(citation: Citation) -> dict[str, object]:
    return {
        "chunk_id": citation.chunk_id,
        "document_id": citation.document_id,
        "title": citation.title,
        "url": citation.url,
    }
