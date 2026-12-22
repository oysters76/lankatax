from __future__ import annotations

import dataclasses
from uuid import uuid4

import pytest

from lankatax_ai.backend.analytics.types import SearchTiming
from lankatax_ai.backend.chat import (
    AnswerDraft,
    CondensedQuestion,
    GraphConfig,
    GraphDeps,
    build_ask_graph,
)
from lankatax_ai.backend.chat.progress import ProgressEvent, ProgressSink, reporting
from lankatax_ai.backend.guardrails import (
    GroundingCheck,
    GuardClassification,
    GuardrailReason,
    InputValidator,
    OutputChecker,
    OutputVerdict,
)
from lankatax_ai.backend.memory.types import Turn
from lankatax_ai.backend.rag.types import PreprocessedQuery, RetrievalResult
from lankatax_ai.backend.services.search.types import SearchOutcome
from lankatax_ai.backend.types import QueryType
from tests.helpers import FakeStructuredLLM

pytestmark = pytest.mark.unit


PAYE_SOURCE = (
    "Every employer is required to deduct income tax from the gross remuneration for every "
    "pay period of every employee who is liable to income tax, at the time such remuneration "
    "is paid or credited. The pay period is a month, week or such other period in respect of "
    "which remuneration is calculated and paid by an employer to an employee."
)

SUPPORTED_SENTENCE = (
    "Every employer is required to deduct income tax from the gross remuneration for every "
    "employee who is liable to income tax [1]."
)


def _result(
    score: float = 0.8, content: str = "PAYE is withheld by employers every month."
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content=content,
        score=score,
        vector_score=score,
        keyword_score=None,
        metadata={"document_title": "PAYE guide", "from_url": "https://ird.gov.lk/paye"},
    )


def _outcome(results: list[RetrievalResult]) -> SearchOutcome:
    return SearchOutcome(
        processed_query=PreprocessedQuery(original="q", expanded="q", query_type=QueryType.factual),
        results=results,
        timings=SearchTiming(),
    )


def _graph(
    responses: dict[type, object],
    search,
    *,
    min_score: float = 0.2,
    guards: bool = True,
):
    fake = FakeStructuredLLM(responses)
    return (
        build_ask_graph(
            GraphDeps(
                llm=fake,  # type: ignore[arg-type]
                search=search,
                config=GraphConfig(min_score=min_score, guard_input=guards, guard_output=guards),
                input_validator=InputValidator(llm=fake) if guards else None,
                output_checker=OutputChecker(llm=fake) if guards else None,
            )
        ),
        fake,
    )


async def test_happy_path_returns_a_grounded_answer():
    queries: list[str] = []

    async def search(query: str) -> SearchOutcome:
        queries.append(query)
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    state = await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    assert state["refused"] is False
    assert state["answer"] == "PAYE is withheld monthly [1]."
    assert state["output_guard"].verdict is OutputVerdict.ok
    assert len(state["evidence"].chunks) == 1
    assert queries == ["How is PAYE withheld?"]
    assert state["timings"]["retrieve"] >= 0


async def test_input_refusal_skips_retrieval():
    called = False

    async def search(query: str) -> SearchOutcome:
        nonlocal called
        called = True
        return _outcome([])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(
                allowed=False, category="off_topic", reason="weather"
            )
        },
        search,
    )

    state = await graph.ainvoke({"question": "What's the weather?", "history": [], "attempts": 0})

    assert state["refused"] is True
    assert state["reason"] is GuardrailReason.off_topic
    assert "Sri Lankan taxation" in state["answer"]
    assert called is False


async def test_no_results_refuses_with_insufficient_context():
    async def search(query: str) -> SearchOutcome:
        return _outcome([])

    graph, _ = _graph(
        {GuardClassification: GuardClassification(allowed=True)},
        search,
    )

    state = await graph.ainvoke(
        {"question": "Capital gains on land?", "history": [], "attempts": 0}
    )

    assert state["refused"] is True
    assert state["reason"] is GuardrailReason.insufficient_context


async def test_low_similarity_is_refused():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result(score=0.05)])

    graph, _ = _graph(
        {GuardClassification: GuardClassification(allowed=True)},
        search,
        min_score=0.2,
    )

    state = await graph.ainvoke({"question": "Something obscure", "history": [], "attempts": 0})

    assert state["refused"] is True
    assert state["reason"] is GuardrailReason.insufficient_context


async def test_ungrounded_answer_is_retried_once_then_accepted():
    drafts = [
        AnswerDraft(answer="PAYE is 50% [1]."),
        AnswerDraft(answer="PAYE is withheld monthly [1]."),
    ]
    groundings = [
        GroundingCheck(grounded=False, unsupported_claims=["PAYE is 50%"]),
        GroundingCheck(grounded=True),
    ]

    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: drafts,
            GroundingCheck: groundings,
        },
        search,
    )

    state = await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    assert state["refused"] is False
    assert state["attempts"] == 1
    assert state["answer"] == "PAYE is withheld monthly [1]."


async def test_second_ungrounded_answer_is_refused():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: [
                AnswerDraft(answer="PAYE is 50% [1]."),
                AnswerDraft(answer="PAYE is 50% [1]."),
            ],
            GroundingCheck: [
                GroundingCheck(grounded=False),
                GroundingCheck(grounded=False),
            ],
        },
        search,
    )

    state = await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    assert state["refused"] is True
    assert state["reason"] is GuardrailReason.ungrounded


async def test_condense_uses_history_when_present():
    from lankatax_ai.backend.memory import Turn

    queries: list[str] = []

    async def search(query: str) -> SearchOutcome:
        queries.append(query)
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            CondensedQuestion: CondensedQuestion(
                question="How is PAYE withheld for company directors?"
            ),
            AnswerDraft: AnswerDraft(answer="Monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    await graph.ainvoke(
        {
            "question": "What about directors?",
            "history": [Turn(role="user", content="How is PAYE withheld?")],
            "attempts": 0,
        }
    )

    assert queries == ["How is PAYE withheld for company directors?"]


async def test_uncited_answer_is_retried_and_can_be_fixed():
    drafts = [
        AnswerDraft(answer="Employers must also maintain PAYE Pay Sheets."),
        AnswerDraft(answer=SUPPORTED_SENTENCE),
    ]

    async def search(query: str) -> SearchOutcome:
        return _outcome([_result(content=PAYE_SOURCE)])

    graph, fake = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: drafts,
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    state = await graph.ainvoke(
        {"question": "How is PAYE withheld by an employer?", "history": [], "attempts": 0}
    )

    assert state["refused"] is False
    assert state["attempts"] == 1
    assert state["answer"] == SUPPORTED_SENTENCE

    prompts = [
        " ".join(str(getattr(message, "content", "")) for message in call)
        for call in fake.calls
        if isinstance(call, list)
    ]
    strict_prompts = [prompt for prompt in prompts if "Only state facts" in prompt]
    assert strict_prompts, "the retry must use the strict instruction"


async def test_strict_retry_names_the_claims_the_guard_rejected():
    drafts = [
        AnswerDraft(answer="Employers must keep PAYE Pay Sheets [1]."),
        AnswerDraft(answer=SUPPORTED_SENTENCE),
    ]
    groundings = [
        GroundingCheck(grounded=False, unsupported_claims=["Pay Sheets are required"]),
        GroundingCheck(grounded=True),
    ]

    async def search(query: str) -> SearchOutcome:
        return _outcome([_result(content=PAYE_SOURCE)])

    graph, fake = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: drafts,
            GroundingCheck: groundings,
        },
        search,
    )

    state = await graph.ainvoke(
        {"question": "How is PAYE withheld by an employer?", "history": [], "attempts": 0}
    )

    assert state["refused"] is False
    prompts = [
        " ".join(str(getattr(message, "content", "")) for message in call)
        for call in fake.calls
        if isinstance(call, list)
    ]
    assert any("Pay Sheets are required" in prompt for prompt in prompts)


async def test_second_uncited_answer_is_refused():
    draft = AnswerDraft(answer="Employers must also maintain PAYE Pay Sheets.")

    async def search(query: str) -> SearchOutcome:
        return _outcome([_result(content=PAYE_SOURCE)])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: [draft, draft],
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    state = await graph.ainvoke(
        {"question": "How is PAYE withheld by an employer?", "history": [], "attempts": 0}
    )

    assert state["refused"] is True
    assert state["reason"] is GuardrailReason.ungrounded


async def test_evidence_numbers_follow_retrieval_order():
    first = _result(content=PAYE_SOURCE)
    second = _result(content="Unrelated text about stamp duty.")

    async def search(query: str) -> SearchOutcome:
        return _outcome([first, second])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer=SUPPORTED_SENTENCE),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    state = await graph.ainvoke(
        {"question": "How is PAYE withheld by an employer?", "history": [], "attempts": 0}
    )

    assert [chunk.chunk_id for chunk in state["evidence"].chunks] == [
        first.chunk_id,
        second.chunk_id,
    ]
    assert state["evidence"].text.startswith("[1] [Source:")
    assert state["evidence"].chunk(2).chunk_id == second.chunk_id


async def test_meta_question_answers_without_retrieval():
    called = False

    async def search(query: str) -> SearchOutcome:
        nonlocal called
        called = True
        return _outcome([])

    graph, _ = _graph(
        {GuardClassification: GuardClassification(allowed=True, category="meta")},
        search,
    )

    state = await graph.ainvoke({"question": "Who are you?", "history": [], "attempts": 0})

    assert state["refused"] is False
    assert "LankaTax" in state["answer"]
    assert "evidence" not in state
    assert called is False


async def test_creator_question_credits_the_builder():
    called = False

    async def search(query: str) -> SearchOutcome:
        nonlocal called
        called = True
        return _outcome([])

    graph, _ = _graph(
        {GuardClassification: GuardClassification(allowed=True, category="meta")},
        search,
    )

    state = await graph.ainvoke({"question": "Who made you?", "history": [], "attempts": 0})

    assert state["refused"] is False
    assert "Risira Nissanka" in state["answer"]
    assert "https://risira.dev" in state["answer"]
    assert called is False


def _collect() -> tuple[list[ProgressEvent], ProgressSink]:
    events: list[ProgressEvent] = []
    return events, events.append


def _steps(events: list[ProgressEvent]) -> list[tuple[str, str]]:
    return [(event.stage, event.status) for event in events]


async def test_progress_reports_each_real_stage_in_order():
    doc = uuid4()
    results = [
        _result(),
        dataclasses.replace(_result(), document_id=doc),
        dataclasses.replace(_result(), document_id=doc),
    ]

    async def search(query: str) -> SearchOutcome:
        return _outcome(results)

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )
    events, sink = _collect()

    with reporting(sink):
        await graph.ainvoke(
            {"question": "How is PAYE withheld?", "history": [], "attempts": 0, "corpus_size": 214}
        )

    assert _steps(events) == [
        ("guard_input", "active"),
        ("guard_input", "done"),
        ("retrieve", "active"),
        ("retrieve", "done"),
        ("answer", "active"),
        ("answer", "done"),
        ("guard_output", "active"),
        ("guard_output", "done"),
    ]
    assert events[2].label == "Searching 214 IRD documents"
    assert events[3].label == "Found 3 passages in 2 documents"
    assert events[3].detail == {"passages": 3, "documents": 2}
    assert events[-1].label == "Every claim matched to a source"


async def test_progress_shows_the_strict_retry():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: [
                AnswerDraft(answer="PAYE is 50% [1]."),
                AnswerDraft(answer="PAYE is withheld monthly [1]."),
            ],
            GroundingCheck: [
                GroundingCheck(grounded=False, unsupported_claims=["PAYE is 50%"]),
                GroundingCheck(grounded=True),
            ],
        },
        search,
    )
    events, sink = _collect()

    with reporting(sink):
        await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    labels = [event.label for event in events if event.stage in {"answer", "guard_output"}]
    assert labels == [
        "Drafting an answer with citations",
        "Answer drafted",
        "Checking every claim against the sources",
        "A claim lacked support, tightening",
        "Rewriting so every claim is sourced",
        "Answer rewritten",
        "Checking every claim against the sources",
        "Every claim matched to a source",
    ]
    assert events[2].label == "Searching IRD documents"  # no corpus size given
    assert events[3].label == "Found 1 passage in 1 document"


async def test_progress_stops_at_an_input_refusal():
    async def search(query: str) -> SearchOutcome:
        return _outcome([])

    graph, _ = _graph(
        {GuardClassification: GuardClassification(allowed=False, category="off_topic")},
        search,
    )
    events, sink = _collect()

    with reporting(sink):
        state = await graph.ainvoke({"question": "Weather?", "history": [], "attempts": 0})

    assert state["refused"] is True
    assert _steps(events) == [("guard_input", "active")]


async def test_progress_is_silent_without_a_sink():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    state = await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    assert state["refused"] is False


async def test_a_failing_sink_does_not_break_the_run():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )

    def broken(event: ProgressEvent) -> None:
        raise RuntimeError("client went away")

    with reporting(broken):
        state = await graph.ainvoke(
            {"question": "How is PAYE withheld?", "history": [], "attempts": 0}
        )

    assert state["answer"] == "PAYE is withheld monthly [1]."


async def test_progress_does_not_claim_checks_that_failed_open():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1].")},
        search,
    )
    events, sink = _collect()

    # No GuardClassification / GroundingCheck response: both classifiers raise,
    # and the guards let the run through unchecked.
    with reporting(sink):
        state = await graph.ainvoke(
            {"question": "How is PAYE withheld?", "history": [], "attempts": 0}
        )

    assert state["refused"] is False
    done = {event.stage: event.label for event in events if event.status == "done"}
    assert done["guard_input"] == "Question accepted"
    assert done["guard_output"] == "Citations checked"


async def test_progress_labels_a_citation_format_retry_without_claiming_a_source_check():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: [
                AnswerDraft(answer="PAYE is withheld monthly."),
                AnswerDraft(answer="PAYE is withheld monthly [1]."),
            ],
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )
    events, sink = _collect()

    with reporting(sink):
        await graph.ainvoke({"question": "How is PAYE withheld?", "history": [], "attempts": 0})

    checks = [e.label for e in events if e.stage == "guard_output" and e.status == "done"]
    assert checks == ["Citations need fixing, retrying", "Every claim matched to a source"]


async def test_progress_reports_a_failed_condense_honestly():
    async def search(query: str) -> SearchOutcome:
        return _outcome([_result()])

    graph, _ = _graph(
        {
            GuardClassification: GuardClassification(allowed=True),
            AnswerDraft: AnswerDraft(answer="PAYE is withheld monthly [1]."),
            GroundingCheck: GroundingCheck(grounded=True),
        },
        search,
    )
    events, sink = _collect()

    # No CondensedQuestion response is scripted, so condensing raises.
    with reporting(sink):
        await graph.ainvoke(
            {
                "question": "And monthly?",
                "history": [Turn(role="user", content="How is PAYE withheld?")],
                "attempts": 0,
            }
        )

    condense = [e.label for e in events if e.stage == "condense"]
    assert condense == ["Reading the conversation", "Using your question as asked"]
