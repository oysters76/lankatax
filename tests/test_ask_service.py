from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from lankatax_ai.backend.chat import AnswerDraft
from lankatax_ai.backend.chat.progress import ProgressEvent, report
from lankatax_ai.backend.config import settings
from lankatax_ai.backend.guardrails import GuardrailReason, RateLimiter
from lankatax_ai.backend.memory import InMemoryConversationStore, Turn
from lankatax_ai.backend.rag.evidence import Evidence
from lankatax_ai.backend.rag.types import RetrievalResult
from lankatax_ai.backend.services.ask import AskDeps, AskOptions, AskRequest, ask
from lankatax_ai.backend.services.errors import (
    GatewayTimeoutError,
    RateLimitError,
    ValidationError,
)
from lankatax_ai.backend.types import TEMPERATURE_RANGE, LlmProvider

pytestmark = pytest.mark.unit


def _result(score: float = 0.8) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="PAYE is withheld by employers every month.",
        score=score,
        vector_score=score,
        keyword_score=None,
        metadata={
            "document_title": "PAYE guide",
            "from_url": "https://ird.gov.lk/paye",
            "page_start": 4,
            "page_end": 5,
        },
    )


class _FakeGraph:
    def __init__(self, state: Mapping[str, Any]) -> None:
        self._state = state
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append(dict(state))
        return {**state, **self._state}


class _SlowGraph:
    async def ainvoke(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        await asyncio.sleep(0.05)
        return dict(state)


def _deps(
    graph: Any,
    *,
    store: Any = None,
    limiter: Any = None,
    slots: Any = None,
) -> AskDeps:
    return AskDeps(
        graph_factory=lambda options: graph,
        conversation_store=store or InMemoryConversationStore(),
        rate_limiter=limiter or RateLimiter(limit=100),
        slots=slots,
    )


def _answer_state(**overrides: Any) -> dict[str, Any]:
    state = {
        "question": "How is PAYE withheld?",
        "answer": "Employers withhold it monthly [1].",
        "refused": False,
        "reason": None,
        "draft": AnswerDraft(answer="Employers withhold it monthly [1]."),
        "evidence": Evidence((_result(),)),
        "timings": {"answer": 4, "retrieve": 7},
        "usage": {"llm_calls": 3},
    }
    return state | overrides


async def test_ask_returns_answer_and_citations_and_persists():
    graph = _FakeGraph(_answer_state())
    store = InMemoryConversationStore()
    deps = _deps(graph, store=store)

    outcome = await ask(AskRequest(question="How is PAYE withheld?"), deps=deps)

    assert outcome.answer == "Employers withhold it monthly [1]."
    assert outcome.refused is False
    assert outcome.citations[0].title == "PAYE guide"
    assert outcome.citations[0].url == "https://ird.gov.lk/paye"
    assert outcome.citations[0].page_start == 4
    assert outcome.citations[0].page_end == 5
    assert outcome.usage.llm_calls == 3
    assert outcome.usage.retrieved_chunks == 1
    assert outcome.timings == {"answer": 4, "retrieve": 7}
    assert graph.calls[0]["history"] == []
    turns = await store.load(outcome.conversation_id, limit=10, owner="anonymous")
    assert [turn.role for turn in turns] == ["user", "assistant"]
    assert turns[1].sources[0]["title"] == "PAYE guide"


async def test_refusal_is_not_persisted():
    graph = _FakeGraph(
        _answer_state(
            answer="I can only answer questions about Sri Lankan taxation.",
            refused=True,
            reason=GuardrailReason.off_topic,
            draft=None,
            evidence=Evidence(),
        )
    )
    store = InMemoryConversationStore()
    deps = _deps(graph, store=store)

    outcome = await ask(AskRequest(question="What's the weather?"), deps=deps)

    assert outcome.refused is True
    assert outcome.reason is GuardrailReason.off_topic
    assert outcome.citations == ()
    assert outcome.follow_up_questions == ()
    assert outcome.conversation_title == ""
    assert await store.load(outcome.conversation_id, limit=10, owner="anonymous") == []


async def test_existing_conversation_history_reaches_the_graph():
    store = InMemoryConversationStore()
    conversation_id = await store.create(fingerprint="user")
    await store.append(
        conversation_id,
        [Turn(role="user", content="How is PAYE withheld?")],
        owner="user",
    )
    graph = _FakeGraph(_answer_state())
    deps = _deps(graph, store=store)

    outcome = await ask(
        AskRequest(
            question="What about directors?",
            conversation_id=conversation_id,
            fingerprint="user",
        ),
        deps=deps,
    )

    assert outcome.conversation_id == conversation_id
    history = graph.calls[0]["history"]
    assert [turn.content for turn in history] == ["How is PAYE withheld?"]
    turns = await store.load(conversation_id, limit=10, owner="user")
    assert len(turns) == 3


async def test_empty_question_is_a_validation_error():
    deps = _deps(_FakeGraph(_answer_state()))

    with pytest.raises(ValidationError, match="must not be empty"):
        await ask(AskRequest(question="   "), deps=deps)


async def test_rate_limit_is_enforced_before_the_graph_runs():
    graph = _FakeGraph(_answer_state())
    deps = _deps(graph, limiter=RateLimiter(limit=1))

    await ask(AskRequest(question="first"), deps=deps)
    with pytest.raises(RateLimitError):
        await ask(AskRequest(question="second"), deps=deps)

    assert len(graph.calls) == 1


async def test_timeout_maps_to_an_upstream_error(monkeypatch):
    monkeypatch.setattr(settings, "ask_timeout_seconds", 0.001)
    deps = _deps(_SlowGraph())

    with pytest.raises(GatewayTimeoutError, match="too long"):
        await ask(AskRequest(question="How is PAYE withheld?"), deps=deps)


async def test_unknown_citation_numbers_are_dropped():
    graph = _FakeGraph(
        _answer_state(
            answer="PAYE is 18% [3].",
            draft=AnswerDraft(answer="PAYE is 18% [3]."),
        )
    )
    deps = _deps(graph)

    outcome = await ask(AskRequest(question="PAYE rate?"), deps=deps)

    assert outcome.citations == ()


async def test_options_are_validated():
    with pytest.raises(ValidationError, match="Top-k"):
        AskOptions(top_k=0)
    with pytest.raises(ValidationError, match="min_score"):
        AskOptions(min_score=2.0)
    with pytest.raises(ValidationError, match="temperature"):
        AskOptions(temperature=2.5)
    assert AskOptions(temperature=2.0).temperature == 2.0


async def test_temperature_range_covers_every_provider():
    assert set(TEMPERATURE_RANGE) == set(LlmProvider)


async def test_busy_slot_rejects_before_running_the_graph():
    slots = asyncio.Semaphore(1)
    await slots.acquire()
    graph = _FakeGraph(_answer_state())
    deps = _deps(graph, slots=slots)

    with pytest.raises(RateLimitError, match="busy"):
        await ask(AskRequest(question="PAYE?"), deps=deps)

    assert graph.calls == []
    slots.release()


async def test_citations_come_from_the_answer_text_not_the_draft_declaration():
    first = _result()
    second = _result()
    graph = _FakeGraph(
        _answer_state(
            answer="Employers withhold it monthly [1].",
            draft=AnswerDraft(
                answer="Employers withhold it monthly [1].",
            ),
            evidence=Evidence((first, second)),
        )
    )

    outcome = await ask(AskRequest(question="How is PAYE withheld?"), deps=_deps(graph))

    assert len(outcome.citations) == 1
    assert outcome.citations[0].chunk_id == str(first.chunk_id)


async def test_follow_up_questions_are_cleaned_deduped_and_limited():
    graph = _FakeGraph(
        _answer_state(
            draft=AnswerDraft(
                answer="Employers withhold it monthly [1].",
                follow_up_questions=[
                    "  When   is PAYE due? ",
                    "when is paye due?",
                    "",
                    "x" * 121,
                    "How do I file PAYE?",
                    "What records must I keep?",
                    "A fourth question?",
                ],
            )
        )
    )

    outcome = await ask(AskRequest(question="How is PAYE withheld?"), deps=_deps(graph))

    assert outcome.follow_up_questions == (
        "When is PAYE due?",
        "How do I file PAYE?",
        "What records must I keep?",
    )


async def test_conversation_title_is_cleaned_and_unquoted():
    graph = _FakeGraph(
        _answer_state(
            draft=AnswerDraft(
                answer="Employers withhold it monthly [1].",
                conversation_title='  "PAYE   withholding rules"  ',
            )
        )
    )

    outcome = await ask(AskRequest(question="How is PAYE withheld?"), deps=_deps(graph))

    assert outcome.conversation_title == "PAYE withholding rules"


async def test_answer_markers_are_renumbered_to_match_the_citation_list():
    first, second, third = _result(), _result(), _result()
    graph = _FakeGraph(
        _answer_state(
            answer="First fact [1]. Second fact [3].",
            draft=AnswerDraft(answer="First fact [1]. Second fact [3]."),
            evidence=Evidence((first, second, third)),
        )
    )

    outcome = await ask(AskRequest(question="Two facts?"), deps=_deps(graph))

    assert outcome.answer == "First fact [1]. Second fact [2]."
    assert [citation.chunk_id for citation in outcome.citations] == [
        str(first.chunk_id),
        str(third.chunk_id),
    ]


class _ReportingGraph:
    """Emits one progress event, like a real node would, then answers."""

    def __init__(self, state: Mapping[str, Any]) -> None:
        self._state = state
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append(dict(state))
        report("retrieve", "active", "Searching IRD documents")
        return {**state, **self._state}


async def test_progress_events_reach_the_sink_with_the_corpus_size():
    graph = _ReportingGraph(_answer_state())

    async def corpus_size() -> int:
        return 214

    deps = dataclasses.replace(_deps(graph), corpus_size=corpus_size)
    events: list[ProgressEvent] = []

    outcome = await ask(
        AskRequest(question="How is PAYE withheld?"), deps=deps, progress=events.append
    )

    assert outcome.refused is False
    assert [event.label for event in events] == ["Searching IRD documents"]
    assert graph.calls[0]["corpus_size"] == 214


async def test_a_failing_corpus_size_lookup_does_not_fail_the_ask():
    graph = _ReportingGraph(_answer_state())

    async def corpus_size() -> int:
        raise RuntimeError("database down")

    deps = dataclasses.replace(_deps(graph), corpus_size=corpus_size)

    outcome = await ask(
        AskRequest(question="How is PAYE withheld?"), deps=deps, progress=lambda e: None
    )

    assert outcome.answer == "Employers withhold it monthly [1]."
    assert "corpus_size" not in graph.calls[0]


async def test_without_a_sink_nothing_is_reported_and_size_is_not_looked_up():
    graph = _ReportingGraph(_answer_state())
    looked_up = False

    async def corpus_size() -> int:
        nonlocal looked_up
        looked_up = True
        return 1

    deps = dataclasses.replace(_deps(graph), corpus_size=corpus_size)

    await ask(AskRequest(question="How is PAYE withheld?"), deps=deps)

    assert looked_up is False
