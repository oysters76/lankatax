"""Case runner tests: conversation reuse, failures and rate-limit propagation."""

from __future__ import annotations

from typing import Any

import pytest

from lankatax_ai.eval.case_runner import evaluate_case
from lankatax_ai.eval.errors import EvalApiError, EvalRateLimitError
from lankatax_ai.eval.types import Expectation, Fact, GoldenCase, SourceRule, Step
from tests.eval_helpers import make_case, make_evidence, make_response

pytestmark = pytest.mark.unit


class _StubClient:
    """Records asks and replays canned responses or raises a canned error."""

    def __init__(
        self,
        responses: list[Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    async def ask(self, question: str, *, conversation_id: str | None = None) -> Any:
        self.calls.append((question, conversation_id))
        if self.error is not None:
            raise self.error
        if not self.responses:
            return make_response(conversation_id=conversation_id or "conv-1")
        return self.responses.pop(0)


async def test_a_single_step_case_is_graded() -> None:
    client = _StubClient()

    result = await evaluate_case(make_case(), client)  # type: ignore[arg-type]

    assert result.passed
    assert result.case_id == "vat-rate-case"
    assert len(result.steps) == 1
    assert client.calls == [("What is the standard VAT rate?", None)]


async def test_a_multi_turn_case_reuses_the_conversation() -> None:
    expect = Expectation(
        facts=[Fact(name="rate", any_of=["18%"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    case = GoldenCase(
        id="multi-turn-case",
        category="multi_turn",
        description="two turns",
        steps=[
            Step(question="What is the VAT rate?", reference_answer="18%.", expect=expect),
            Step(question="And when is it due?", reference_answer="The 20th.", expect=expect),
        ],
        provenance=[],
    )
    client = _StubClient(
        responses=[
            make_response(answer="18% [1].", conversation_id="conv-42"),
            make_response(answer="18%, due on the 20th [1].", conversation_id="conv-42"),
        ]
    )

    result = await evaluate_case(case, client)  # type: ignore[arg-type]

    assert [call[1] for call in client.calls] == [None, "conv-42"]
    assert len(result.steps) == 2
    assert result.passed


async def test_a_request_error_stops_the_remaining_steps() -> None:
    case = GoldenCase(
        id="two-step-case",
        category="multi_turn",
        description="two turns",
        steps=[
            Step(question="first", reference_answer="18%.", expect=Expectation()),
            Step(question="second", reference_answer="18%.", expect=Expectation()),
        ],
        provenance=[],
    )
    client = _StubClient(error=EvalApiError(503, "unavailable", "busy"))

    result = await evaluate_case(case, client)  # type: ignore[arg-type]

    assert len(result.steps) == 1
    assert result.steps[0].error == "unavailable: busy"
    assert result.steps[0].failure_modes == ["request_error"]
    assert not result.passed
    assert len(client.calls) == 1


async def test_an_unexpected_exception_is_captured_per_step() -> None:
    client = _StubClient(error=RuntimeError("provider exploded"))

    result = await evaluate_case(make_case(), client)  # type: ignore[arg-type]

    assert result.steps[0].error == "RuntimeError: provider exploded"
    assert not result.passed


async def test_rate_limiting_propagates_instead_of_being_swallowed() -> None:
    client = _StubClient(error=EvalRateLimitError("slow down"))

    with pytest.raises(EvalRateLimitError):
        await evaluate_case(make_case(), client)  # type: ignore[arg-type]


async def test_a_follow_up_counts_the_first_turn_evidence() -> None:
    expect = Expectation(facts=[Fact(name="rate", any_of=["18%"])])
    case = GoldenCase(
        id="two-turn-case",
        category="multi_turn",
        description="follow-up",
        steps=[
            Step(question="VAT rate?", reference_answer="18%.", expect=expect),
            Step(question="And the rate again?", reference_answer="18%.", expect=expect),
        ],
        provenance=[],
    )
    client = _StubClient(
        responses=[
            make_response(
                answer="18% [1].",
                evidence=[make_evidence(content="The VAT rate is 18% from 1 January 2024.")],
            ),
            make_response(answer="18% [1].", evidence=[]),
        ]
    )

    result = await evaluate_case(case, client)  # type: ignore[arg-type]

    assert [
        check.passed
        for step in result.steps
        for check in step.checks
        if check.name == "facts_in_context"
    ] == [True, True]
