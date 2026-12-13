"""Builders for golden-set evaluation tests."""

from __future__ import annotations

from datetime import date

from lankatax_ai.eval.types import (
    AskCitation,
    AskEvidence,
    AskResult,
    AskUsage,
    CheckResult,
    Expectation,
    Fact,
    GoldenCase,
    Provenance,
    SourceRule,
    Step,
    StepResult,
)


def make_case(
    *,
    case_id: str = "vat-rate-case",
    category: str = "rate",
    question: str = "What is the standard VAT rate?",
    reference: str | None = "The standard VAT rate is 18%.",
    expect: Expectation | None = None,
    ragas: bool = True,
    steps: list[Step] | None = None,
    provenance: list[Provenance] | None = None,
) -> GoldenCase:
    """A valid single-step case, overridable field by field."""
    if steps is None:
        steps = [
            Step(question=question, reference_answer=reference, expect=expect or default_expect())
        ]
    if provenance is None and category not in {"refusal", "meta"}:
        provenance = [
            Provenance(
                url="https://www.ird.gov.lk/en/Type%20of%20Taxes/SitePages/Value%20Added%20Tax%20(VAT).aspx?menuid=1204",
                quote="From 01.01.2024 18%",
                accessed=date(2026, 12, 13),
            )
        ]
    return GoldenCase(
        id=case_id,
        category=category,  # type: ignore[arg-type]
        description="test case",
        steps=steps,
        ragas=ragas,
        provenance=provenance or [],
    )


def default_expect() -> Expectation:
    return Expectation(
        facts=[Fact(name="rate", any_of=["18%"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )


def make_citation(
    *,
    title: str = "Value Added Tax (VAT)",
    url: str
    | None = "https://www.ird.gov.lk/en/Type%20of%20Taxes/SitePages/Value%20Added%20Tax%20(VAT).aspx?menuid=1204",
    chunk_id: str = "c1",
    score: float = 0.9,
) -> AskCitation:
    return AskCitation(
        chunk_id=chunk_id,
        document_id="d1",
        title=title,
        url=url,
        snippet="snippet",
        score=score,
    )


def make_evidence(
    *, content: str = "From 01.01.2024 18%", title: str = "Value Added Tax (VAT)"
) -> AskEvidence:
    return AskEvidence(
        chunk_id="c1",
        document_id="d1",
        content=content,
        score=0.9,
        title=title,
        url="https://www.ird.gov.lk/vat",
        page_start=1,
        page_end=2,
    )


def make_response(
    *,
    answer: str = "The standard VAT rate is 18% [1].",
    refused: bool = False,
    reason: str | None = None,
    citations: list[AskCitation] | None = None,
    evidence: list[AskEvidence] | None = None,
    follow_ups: list[str] | None = None,
    title: str = "",
    retrieved_chunks: int = 1,
    llm_calls: int = 1,
    latency_ms: int = 120,
    conversation_id: str = "conv-1",
) -> AskResult:
    """One parsed API response; cite ``[1]`` by default so citations resolve."""
    if citations is None:
        citations = [] if refused else [make_citation()]
    return AskResult(
        conversation_id=conversation_id,
        answer=answer,
        refused=refused,
        reason=reason,
        citations=citations,
        evidence=evidence if evidence is not None else [make_evidence()],
        usage=AskUsage(
            llm_calls=llm_calls,
            answer_chars=len(answer),
            retrieved_chunks=retrieved_chunks,
        ),
        follow_up_questions=follow_ups or [],
        conversation_title=title,
        latency_ms=latency_ms,
        raw={},
    )


def make_step_result(
    *,
    case_id: str = "vat-rate-case",
    category: str = "rate",
    step_index: int = 0,
    expect: Expectation | None = None,
    response: AskResult | None = None,
    checks: list[CheckResult] | None = None,
    failure_modes: list[str] | None = None,
    error: str | None = None,
) -> StepResult:
    return StepResult(
        case_id=case_id,
        category=category,
        step_index=step_index,
        question="q",
        expected=expect or default_expect(),
        response=response,
        checks=checks or [CheckResult(name="behavior", passed=True)],
        failure_modes=failure_modes or [],
        error=error,
    )


def passing_checks(*names: str) -> list[CheckResult]:
    return [CheckResult(name=name, passed=True) for name in names]
