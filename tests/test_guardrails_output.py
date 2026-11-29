from __future__ import annotations

import pytest

from lankatax_ai.backend.guardrails import (
    GroundingCheck,
    GuardrailReason,
    OutputChecker,
    OutputVerdict,
)
from tests.helpers import FakeStructuredLLM

pytestmark = pytest.mark.unit


def _checker(grounding: GroundingCheck | None = None) -> tuple[OutputChecker, FakeStructuredLLM]:
    fake = FakeStructuredLLM({GroundingCheck: grounding} if grounding else None)
    return OutputChecker(llm=fake), fake  # type: ignore[arg-type]


async def test_empty_answer_is_refused():
    checker, _ = _checker()

    result = await checker.check(question="q", answer="  ", context="c", citation_count=1)

    assert result.verdict is OutputVerdict.refuse
    assert result.reason is GuardrailReason.empty


async def test_unknown_citation_triggers_a_retry():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="q",
        answer="PAYE is withheld monthly [3].",
        context="[1] PAYE ...",
        citation_count=2,
    )

    assert result.verdict is OutputVerdict.retry
    assert result.reason is GuardrailReason.ungrounded
    assert "3" in result.detail


async def test_raw_html_is_refused():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="q",
        answer="<script>alert(1)</script>",
        context="c",
        citation_count=1,
    )

    assert result.verdict is OutputVerdict.refuse
    assert result.reason is GuardrailReason.unsafe


async def test_ungrounded_answer_triggers_a_retry():
    checker, _ = _checker(
        GroundingCheck(
            grounded=False,
            unsupported_claims=["PAYE is 50%"],
            reason="context says 18%",
        )
    )

    result = await checker.check(
        question="q",
        answer="PAYE is 50% [1].",
        context="[1] PAYE is 18%.",
        citation_count=1,
    )

    assert result.verdict is OutputVerdict.retry
    assert result.unsupported == ("PAYE is 50%",)


async def test_grounded_answer_passes_and_masks_pii():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="q",
        answer="Write to tax@example.com about PAYE [1].",
        context="[1] PAYE ...",
        citation_count=1,
    )

    assert result.verdict is OutputVerdict.ok
    assert "tax@example.com" not in result.answer
    assert "[redacted-email]" in result.answer


async def test_classifier_failure_accepts_the_answer():
    checker, fake = _checker(GroundingCheck(grounded=True))
    fake.error = RuntimeError("provider down")

    result = await checker.check(
        question="q",
        answer="PAYE is withheld [1].",
        context="[1] PAYE ...",
        citation_count=1,
    )

    assert result.verdict is OutputVerdict.ok


CIRCULAR = (
    "Paragraph Contents Page\n"
    "05 Responsibilities of Employer and PAYE Pay - Sheet (PAYE/T6) 05\n"
    "Every employer is required to deduct income tax from the gross remuneration for every "
    "pay period of every employee who is liable to income tax, at the time such remuneration "
    "is paid or credited. The pay period is a month, week or such other period in respect of "
    "which remuneration is calculated and paid by an employer to an employee, and "
    "accordingly, the tax should be deducted and remitted monthly. "
    "The Commissioner General of Inland Revenue specifies Tax Tables which are to be used in "
    "making such tax deductions. At large, the employers apply one month pay period and "
    "therefore, PAYE Tax Tables have been prepared on monthly basis. The total deducted "
    "amount should be remitted to the department on or before 15th of the following month. "
    "The value of non-cash benefits should be added to the remuneration for PAYE tax "
    "calculations."
)

PAYE_ANSWER = (
    "PAYE is withheld by an employer by deducting income tax from the gross remuneration of "
    "each employee who is liable to income tax at the time that remuneration is paid or "
    "credited [1]. This is done according to the PAYE tax tables specified by the "
    "Commissioner General of Inland Revenue [1]. Employers typically apply a monthly pay "
    "period for these deductions, and the total deducted amount must be remitted to the "
    "department by the 15th of the following month [1]."
)

PAY_SHEET_CLAIM = (
    "Additionally, employers are required to maintain PAYE Pay Sheets for each employee and "
    "ensure that the full remuneration, including non-cash benefits, is recorded before "
    "applying the tax tables [1]."
)


async def test_sentence_with_terms_absent_from_sources_triggers_a_retry():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="How is PAYE withheld by an employer?",
        answer=f"{PAYE_ANSWER} {PAY_SHEET_CLAIM}",
        context="[1] circular",
        citation_count=1,
        sources=[CIRCULAR],
    )

    assert result.verdict is OutputVerdict.retry
    assert result.reason is GuardrailReason.ungrounded
    assert len(result.unsupported) == 1
    assert "Pay Sheets" in result.unsupported[0]


async def test_sentences_supported_by_the_cited_chunks_pass():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="How is PAYE withheld by an employer?",
        answer=PAYE_ANSWER,
        context="[1] circular",
        citation_count=1,
        sources=[CIRCULAR],
    )

    assert result.verdict is OutputVerdict.ok
    assert result.unsupported == ()


async def test_short_sentences_are_not_judged_on_terms():
    checker, _ = _checker(GroundingCheck(grounded=True))

    result = await checker.check(
        question="What is the VAT rate?",
        answer="The rate is 18% [1].",
        context="[1] table",
        citation_count=1,
        sources=["Pay period is a month, week or such other period."],
    )

    assert result.verdict is OutputVerdict.ok


async def test_sentence_cited_to_the_wrong_chunk_triggers_a_retry():
    checker, _ = _checker(GroundingCheck(grounded=True))
    other = "Pay period is a month, week or such other period."

    result = await checker.check(
        question="How is PAYE withheld by an employer?",
        answer=PAYE_ANSWER,
        context="[1] circular [2] other",
        citation_count=2,
        sources=[CIRCULAR, other],
    )

    assert result.verdict is OutputVerdict.ok

    result = await checker.check(
        question="How is PAYE withheld by an employer?",
        answer=PAYE_ANSWER.replace("[1]", "[2]"),
        context="[1] circular [2] other",
        citation_count=2,
        sources=[CIRCULAR, other],
    )

    assert result.verdict is OutputVerdict.retry
    assert len(result.unsupported) == 3


async def test_unsupported_clause_is_not_hidden_behind_a_supported_one():
    checker, _ = _checker(GroundingCheck(grounded=True))
    answer = (
        "Employers are required to remit the total deducted amount to the department by "
        "the 15th of the following month and maintain PAYE Pay Sheets for records [1]."
    )

    result = await checker.check(
        question="How is PAYE withheld by an employer?",
        answer=answer,
        context="[1] circular",
        citation_count=1,
        sources=[CIRCULAR],
    )

    expected = (
        "Employers are required to remit the total deducted amount to the department by "
        "the 15th of the following month and maintain PAYE Pay Sheets for records"
    )
    assert result.verdict is OutputVerdict.retry
    assert result.unsupported == (expected,)
