"""RAGAS scorer tests: inputs, skipping rules, clamping and error capture.

The metric objects are stubs; no network call and no OPENAI_API_KEY is needed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ragas")

from lankatax_ai.eval.ragas_metrics import RagasScorers, strip_citations
from lankatax_ai.eval.types import (
    CaseResult,
    Expectation,
    Fact,
    GoldenCase,
    Step,
    StepResult,
)
from tests.eval_helpers import make_case, make_evidence, make_response

pytestmark = pytest.mark.unit


class _FakeMetric:
    def __init__(self, value: Any = 0.9, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(value=self.value)


def _scorers(**overrides: _FakeMetric) -> RagasScorers:
    scorers = RagasScorers.__new__(RagasScorers)
    defaults = {
        "faithfulness": _FakeMetric(),
        "answer_relevancy": _FakeMetric(),
        "factual_correctness": _FakeMetric(),
        "context_precision": _FakeMetric(),
        "context_recall": _FakeMetric(),
    }
    for name, metric in (defaults | overrides).items():
        setattr(scorers, f"_{name}", metric)
    return scorers


def _result(
    case: GoldenCase,
    *,
    answers: list[str] | None = None,
    refused: bool = False,
    evidence: list[Any] | None = None,
) -> CaseResult:
    texts = answers or ["The standard VAT rate is 18% [1]." for _ in case.steps]
    steps = [
        StepResult(
            case_id=case.id,
            category=case.category,
            step_index=index,
            question=step.question,
            expected=step.expect,
            response=make_response(
                answer=texts[index],
                refused=refused,
                citations=[] if refused else None,
                evidence=evidence if evidence is not None else [make_evidence()],
            ),
        )
        for index, step in enumerate(case.steps)
    ]
    return CaseResult(case_id=case.id, category=case.category, steps=steps)


async def test_every_metric_receives_the_expected_arguments() -> None:
    scorers = _scorers()
    case = make_case()

    scores = await scorers.score_case(case, _result(case))

    assert scores is not None
    assert scores.errors == []
    assert scores.faithfulness == 0.9

    faithfulness = scorers._faithfulness.calls[0]
    assert faithfulness["user_input"] == "What is the standard VAT rate?"
    assert faithfulness["response"] == "The standard VAT rate is 18%."
    assert faithfulness["retrieved_contexts"] == ["From 01.01.2024 18%"]

    relevance = scorers._answer_relevancy.calls[0]
    assert relevance["user_input"] == "What is the standard VAT rate?"
    assert relevance["response"] == "The standard VAT rate is 18%."

    factual = scorers._factual_correctness.calls[0]
    assert factual["reference"] == "The standard VAT rate is 18%."

    precision = scorers._context_precision.calls[0]
    assert precision["reference"] == "The standard VAT rate is 18%."

    recall = scorers._context_recall.calls[0]
    assert recall["retrieved_contexts"] == ["From 01.01.2024 18%"]


async def test_citation_markers_are_stripped_before_scoring() -> None:
    scorers = _scorers()
    case = make_case()

    await scorers.score_case(case, _result(case))

    assert scorers._faithfulness.calls[0]["response"] == "The standard VAT rate is 18%."


async def test_evidence_is_deduplicated_across_steps() -> None:
    expect = Expectation(facts=[Fact(name="rate", any_of=["18%"])])
    case = GoldenCase(
        id="two-step-case",
        category="multi_turn",
        description="two turns",
        steps=[
            Step(question="VAT rate?", reference_answer="18%.", expect=expect),
            Step(question="And the deadline?", reference_answer="The 20th.", expect=expect),
        ],
        provenance=[],
    )
    same = [
        make_evidence(content="From 01.01.2024 18%"),
        make_evidence(content="From 01.01.2024 18%"),
    ]
    scorers = _scorers()

    await scorers.score_case(case, _result(case, evidence=same))

    assert scorers._context_recall.calls[0]["retrieved_contexts"] == ["From 01.01.2024 18%"]
    assert scorers._faithfulness.calls[0]["user_input"] == "VAT rate?\nAnd the deadline?"


async def test_a_ragas_opt_out_case_is_not_scored() -> None:
    scorers = _scorers()
    case = make_case(ragas=False)

    assert await scorers.score_case(case, _result(case)) is None
    assert scorers._faithfulness.calls == []


async def test_a_refused_case_is_skipped_and_flagged() -> None:
    scorers = _scorers()
    case = make_case()

    scores = await scorers.score_case(case, _result(case, refused=True))

    assert scores is not None
    assert scores.faithfulness is None
    assert scores.errors == ["ragas skipped: refused step"]
    assert scorers._faithfulness.calls == []


async def test_a_case_without_a_reference_answer_is_skipped() -> None:
    scorers = _scorers()
    case = make_case(reference=None)

    scores = await scorers.score_case(case, _result(case))

    assert scores is not None
    assert scores.errors == ["ragas skipped: no reference answer"]


async def test_a_case_without_evidence_is_skipped() -> None:
    scorers = _scorers()
    case = make_case()

    scores = await scorers.score_case(case, _result(case, evidence=[]))

    assert scores is not None
    assert scores.errors == ["ragas skipped: no evidence"]
    assert scorers._context_precision.calls == []


async def test_a_case_with_a_request_error_is_skipped() -> None:
    scorers = _scorers()
    case = make_case()
    result = _result(case)
    result.steps[0].error = "503: unavailable"

    scores = await scorers.score_case(case, result)

    assert scores is not None
    assert scores.errors == ["ragas skipped: request error"]


async def test_metric_failures_are_recorded_without_losing_the_others() -> None:
    scorers = _scorers(faithfulness=_FakeMetric(error=RuntimeError("judge timed out")))
    case = make_case()

    scores = await scorers.score_case(case, _result(case))

    assert scores is not None
    assert scores.faithfulness is None
    assert scores.factual_correctness == 0.9
    assert any(error.startswith("faithfulness:") for error in scores.errors)


async def test_out_of_range_and_nan_values_are_handled() -> None:
    scorers = _scorers(
        faithfulness=_FakeMetric(value=1.4),
        answer_relevancy=_FakeMetric(value=-0.2),
        factual_correctness=_FakeMetric(value=math.nan),
    )
    case = make_case()

    scores = await scorers.score_case(case, _result(case))

    assert scores is not None
    assert scores.faithfulness == 1.0
    assert scores.answer_relevancy == 0.0
    assert scores.factual_correctness is None
    assert "factual_correctness: nan" in scores.errors


def test_strip_citations_removes_marker_spacing() -> None:
    assert (
        strip_citations("The rate is 18% [1] and due soon [2].") == "The rate is 18% and due soon."
    )


async def test_a_missing_value_is_reported_as_an_error() -> None:
    scorers = _scorers(context_recall=_FakeMetric(value=None))
    case = make_case()

    scores = await scorers.score_case(case, _result(case))

    assert scores is not None
    assert scores.context_recall is None
    assert "context_recall: no value" in scores.errors
