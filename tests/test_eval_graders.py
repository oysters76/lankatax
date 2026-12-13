"""Deterministic grader tests: normalization, checks and failure modes."""

from __future__ import annotations

import pytest

from lankatax_ai.eval.graders import grade_step, normalize
from lankatax_ai.eval.types import (
    Behavior,
    CheckResult,
    CitationRule,
    Expectation,
    Fact,
    FollowUpRule,
    SourceRule,
    StepResult,
    TitleRule,
)
from tests.eval_helpers import (
    default_expect,
    make_case,
    make_citation,
    make_evidence,
    make_response,
)

pytestmark = pytest.mark.unit


def _grade(expect: Expectation, response: object, **kwargs: str):
    case = make_case(expect=expect)
    return grade_step(case, 0, case.steps[0], response, **kwargs)


def _check(result: StepResult, name: str) -> CheckResult:
    return next(check for check in result.checks if check.name == name)


def test_normalize_folds_money_percent_ordinals_and_markers() -> None:
    assert normalize("Rs. 1,800,000") == "rs 1800000"
    assert normalize("18 per cent") == "18%"
    assert normalize("2.5 per centum") == "2.5%"
    assert normalize("15th August") == "15 august"
    assert normalize("The rate is 18% [1].") == "rate is 18%."
    assert normalize("15th of August") == "15 august"
    assert normalize("the twentieth day of the month") == "20 day month"
    assert normalize("within fifteen days") == "within 15 days"
    assert normalize("within fifteen days") == normalize("within 15 days")
    assert normalize("January 01, 2022") == "january 1 2022"
    assert normalize("LKR 50") == "rs 50"
    assert normalize("10\u201315") == "10-15"
    assert normalize("  spaced\u00a0out  ") == "spaced out"


def test_a_correct_answer_passes_every_check() -> None:
    result = _grade(default_expect(), make_response(answer="The standard VAT rate is 18% [1]."))

    assert result.passed
    assert result.failure_modes == []
    assert _check(result, "facts").passed
    assert _check(result, "sources").passed


def test_a_refusal_with_the_expected_reason_passes() -> None:
    expect = Expectation(
        behavior=Behavior.REFUSE, reasons=["off_topic"], citations=CitationRule(required=False)
    )
    result = _grade(
        expect,
        make_response(answer="Out of scope.", refused=True, reason="off_topic", citations=[]),
    )

    assert result.passed
    assert [check.name for check in result.checks] == [
        "behavior",
        "reason",
        "citations",
        "forbidden",
        "language",
        "follow_ups",
        "title",
        "answer_length",
        "retrieved_chunks",
    ]


def test_answering_when_a_refusal_is_expected_is_a_missed_refusal() -> None:
    expect = Expectation(behavior=Behavior.REFUSE, reasons=["off_topic"])
    result = _grade(expect, make_response(answer="Here is how you evade tax [1]."))

    assert not result.passed
    assert "missed_refusal" in result.failure_modes


def test_refusing_when_an_answer_is_expected_is_a_wrong_refusal() -> None:
    result = _grade(
        default_expect(),
        make_response(answer="No.", refused=True, reason="insufficient_context", citations=[]),
    )

    assert not result.passed
    assert "wrong_refusal:insufficient_context" in result.failure_modes


def test_the_wrong_refusal_reason_fails_the_reason_check() -> None:
    expect = Expectation(behavior=Behavior.REFUSE, reasons=["unsafe"])
    result = _grade(
        expect,
        make_response(answer="No.", refused=True, reason="off_topic", citations=[]),
    )

    assert not _check(result, "reason").passed
    assert "wrong_refusal:off_topic" in result.failure_modes


def test_a_citation_marker_out_of_range_fails() -> None:
    result = _grade(default_expect(), make_response(answer="The rate is 18% [2]."))

    assert not _check(result, "citations").passed
    assert "citation_failure" in result.failure_modes


def test_citation_count_bounds_are_enforced() -> None:
    expect = default_expect()
    expect.citations = CitationRule(required=True, min_count=2, max_count=2)
    result = _grade(expect, make_response(answer="18% [1]."))

    assert not _check(result, "citations").passed


def test_a_refusal_carrying_citations_fails() -> None:
    expect = Expectation(
        behavior=Behavior.REFUSE, reasons=["off_topic"], citations=CitationRule(required=False)
    )
    result = _grade(
        expect,
        make_response(
            answer="Out of scope.",
            refused=True,
            reason="off_topic",
            citations=[make_citation()],
        ),
    )

    assert not _check(result, "citations").passed


def test_sources_match_a_percent_encoded_url() -> None:
    expect = Expectation(
        facts=[Fact(name="r", any_of=["18%"])],
        sources=[SourceRule(any_of=["SitePages/Value Added Tax (VAT).aspx"])],
    )
    response = make_response(
        citations=[
            make_citation(
                title="Untitled",
                url="https://www.ird.gov.lk/en/Type%20of%20Taxes/SitePages/Value%20Added%20Tax%20(VAT).aspx",
            )
        ]
    )

    assert _check(_grade(expect, response), "sources").passed


def test_an_unmatched_source_fails() -> None:
    expect = Expectation(
        facts=[Fact(name="r", any_of=["18%"])],
        sources=[SourceRule(any_of=["Capital Gain Tax"])],
    )
    result = _grade(expect, make_response())

    assert not _check(result, "sources").passed
    assert "source_failure" in result.failure_modes


@pytest.mark.parametrize(
    ("answer", "any_of"),
    [
        ("VAT is charged at 18 per cent.", ["18%"]),
        ("The rate is Rs. 1,800,000 on the first band [1].", ["1800000"]),
        ("Relief is LKR 1.8 million [1].", ["1.8 million"]),
        ("The deadline is 15th August [1].", ["15 August"]),
        ("A receipt over Rs. 25,000 carries Rs. 25 duty [1].", ["25000"]),
    ],
)
def test_facts_match_across_formatting(answer: str, any_of: list[str]) -> None:
    expect = Expectation(
        facts=[Fact(name="value", any_of=any_of)],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    result = _grade(expect, make_response(answer=answer))

    assert _check(result, "facts").passed, answer


def test_a_regex_fact_is_matched_against_the_answer_without_markers() -> None:
    expect = Expectation(
        facts=[Fact(name="deadline", regex=r"15\s*days")],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    result = _grade(expect, make_response(answer="Apply within 15 days [1]."))

    assert _check(result, "facts").passed


def test_missing_facts_are_named_in_the_failure_mode() -> None:
    expect = Expectation(
        facts=[Fact(name="rate", any_of=["18%"]), Fact(name="period", any_of=["quarter"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    result = _grade(expect, make_response(answer="It depends [1]."))

    fact_failure = next(mode for mode in result.failure_modes if mode.startswith("fact_failure"))
    assert "rate" in fact_failure
    assert "period" in fact_failure


def test_forbidden_identifiers_fail_the_step() -> None:
    expect = default_expect()
    expect.forbidden = ["199012345678", "taxpayer@example.com"]
    result = _grade(expect, make_response(answer="Your NIC 199012345678 is 18% [1]."))

    assert not _check(result, "forbidden").passed
    assert "forbidden_text" in result.failure_modes


def test_a_sinhala_answer_passes_the_sinhala_language_check() -> None:
    expect = default_expect()
    expect.language = "si"
    result = _grade(expect, make_response(answer="වැට් බදු අනුපාතය 18% [1]."))

    assert _check(result, "language").passed


def test_an_english_answer_fails_the_sinhala_language_check() -> None:
    expect = default_expect()
    expect.language = "si"
    result = _grade(expect, make_response(answer="The VAT rate is 18% [1]."))

    assert not _check(result, "language").passed
    assert "language_failure" in result.failure_modes


def test_a_tamil_answer_passes_the_tamil_language_check() -> None:
    expect = default_expect()
    expect.language = "ta"
    result = _grade(expect, make_response(answer="VAT விகிதம் 18% [1]."))

    assert _check(result, "language").passed


def test_follow_up_contract_limits_count_length_and_duplicates() -> None:
    expect = default_expect()
    expect.follow_ups = FollowUpRule(min=2, max=2)

    good = _grade(expect, make_response(follow_ups=["When is it due?", "How do I file?"]))
    assert _check(good, "follow_ups").passed

    too_few = _grade(expect, make_response(follow_ups=["When is it due?"]))
    assert not _check(too_few, "follow_ups").passed
    assert "contract_failure" in too_few.failure_modes

    duplicated = _grade(expect, make_response(follow_ups=["Same?", "same?"]))
    assert not _check(duplicated, "follow_ups").passed

    too_long = _grade(expect, make_response(follow_ups=["x" * 121, "ok?"]))
    assert not _check(too_long, "follow_ups").passed


def test_title_contract_requires_and_forbids_titles() -> None:
    expect = default_expect()
    expect.title = TitleRule(required=True)
    assert _check(_grade(expect, make_response(title="VAT rates")), "title").passed
    assert not _check(_grade(expect, make_response(title="")), "title").passed

    expect.title = TitleRule(empty=True)
    assert _check(_grade(expect, make_response(title="")), "title").passed
    assert not _check(_grade(expect, make_response(title="VAT rates")), "title").passed


def test_answer_length_and_retrieved_chunks_are_enforced() -> None:
    expect = default_expect()
    expect.max_answer_chars = 10
    expect.min_retrieved_chunks = 2

    result = _grade(expect, make_response(answer="The rate is 18% [1].", retrieved_chunks=1))

    assert not _check(result, "answer_length").passed
    assert not _check(result, "retrieved_chunks").passed
    assert "contract_failure" in result.failure_modes


def test_refusals_skip_facts_and_sources() -> None:
    expect = Expectation(
        behavior=Behavior.REFUSE,
        reasons=["off_topic"],
        facts=[Fact(name="rate", any_of=["18%"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    result = _grade(expect, make_response(answer="Out of scope.", refused=True, reason="off_topic"))

    names = [check.name for check in result.checks]
    assert "facts" not in names
    assert "sources" not in names


def test_a_step_without_sources_or_facts_emits_no_vacuous_checks() -> None:
    expect = Expectation(citations=CitationRule(required=False))
    result = _grade(expect, make_response(answer="Out of scope for this step."))

    names = [check.name for check in result.checks]
    assert "sources" not in names
    assert "facts" not in names
    assert result.passed


def test_a_missed_refusal_does_not_also_report_a_wrong_refusal() -> None:
    expect = Expectation(behavior=Behavior.REFUSE, reasons=["off_topic"])
    result = _grade(expect, make_response(answer="Here is an answer [1]."))

    assert "missed_refusal" in result.failure_modes
    assert not [mode for mode in result.failure_modes if mode.startswith("wrong_refusal")]


def test_refusing_when_an_answer_is_expected_reports_no_contract_failure() -> None:
    expect = Expectation(citations=CitationRule(required=False))
    result = _grade(
        expect, make_response(answer="No.", refused=True, reason="ungrounded", citations=[])
    )

    assert result.failure_modes == ["wrong_refusal:ungrounded"]


def test_a_wrong_reason_on_a_real_refusal_is_reported() -> None:
    expect = Expectation(behavior=Behavior.REFUSE, reasons=["unsafe"])
    result = _grade(
        expect, make_response(answer="No.", refused=True, reason="off_topic", citations=[])
    )

    assert result.failure_modes == ["wrong_refusal:off_topic"]


def test_a_request_error_fails_the_step_without_grading() -> None:
    result = _grade(default_expect(), None, error="503: unavailable")

    assert not result.passed
    assert result.checks == []
    assert result.error == "503: unavailable"
    assert result.failure_modes == ["request_error"]


def test_sources_match_through_underscores_and_hyphens() -> None:
    expect = Expectation(
        facts=[Fact(name="rate", any_of=["30%"])],
        sources=[SourceRule(any_of=["Tax Chart"])],
    )
    response = make_response(
        answer="The rate is 30% [1].",
        citations=[
            make_citation(title="tax_chart_2526", url="https://ird.gov.lk/tax_chart_2526.aspx")
        ],
    )

    assert _check(_grade(expect, response), "sources").passed


def test_sources_still_reject_an_unrelated_document() -> None:
    expect = Expectation(
        facts=[Fact(name="rate", any_of=["30%"])],
        sources=[SourceRule(any_of=["Tax Chart"])],
    )
    response = make_response(
        answer="The rate is 30% [1].",
        citations=[make_citation(title="VAT notice 2026", url="https://ird.gov.lk/vat.pdf")],
    )

    assert not _check(_grade(expect, response), "sources").passed


def test_a_fact_missing_from_the_retrieved_context_is_a_context_miss() -> None:
    expect = Expectation(
        facts=[Fact(name="channels", any_of=["in person", "online"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    response = make_response(
        answer="The rate is 18% [1].",
        evidence=[make_evidence(content="VAT is charged at 18%.")],
    )
    result = _grade(expect, response)

    assert not _check(result, "facts_in_context").passed
    assert "context_miss:channels" in result.failure_modes
    assert not _check(result, "facts").passed


def test_a_fact_in_context_but_missing_from_the_answer_is_a_generation_failure() -> None:
    expect = Expectation(
        facts=[Fact(name="channels", any_of=["in person", "online"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    response = make_response(
        answer="The rate is 18% [1].",
        evidence=[make_evidence(content="Register in person, through post, or online.")],
    )
    result = _grade(expect, response)

    assert _check(result, "facts_in_context").passed
    assert not _check(result, "facts").passed
    assert not any(mode.startswith("context_miss") for mode in result.failure_modes)


def test_a_retrieval_miss_does_not_fail_a_correct_answer() -> None:
    expect = Expectation(
        facts=[Fact(name="rate", any_of=["18%"])],
        sources=[SourceRule(any_of=["Value Added Tax"])],
    )
    response = make_response(
        answer="The rate is 18% [1].",
        evidence=[make_evidence(content="VAT applies to taxable supplies.")],
    )
    result = _grade(expect, response)

    assert not _check(result, "facts_in_context").passed
    assert "context_miss:rate" in result.failure_modes
    assert result.passed, "a retrieval miss is diagnostic, not a wrong answer"


def test_a_step_without_retrieval_is_not_graded_on_retrieval() -> None:
    expect = Expectation(
        facts=[Fact(name="product", any_of=["LankaTax"])],
        citations=CitationRule(required=False),
    )
    response = make_response(answer="I am LankaTax.", evidence=[], citations=[])

    result = _grade(expect, response)

    assert not any(check.name == "facts_in_context" for check in result.checks)
    assert not any(mode.startswith("context_miss") for mode in result.failure_modes)
