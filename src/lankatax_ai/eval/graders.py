"""Deterministic, model-free checks for one answer step.

Normalisation is deliberately aggressive: it compares *content*, not
formatting. Money separators, ordinal suffixes, percent spacing, unicode dashes
and citation markers all disappear before matching.
"""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import unquote

from lankatax_ai.eval.types import (
    AskResult,
    Behavior,
    CaseResult,
    CheckResult,
    Expectation,
    Fact,
    GoldenCase,
    SourceRule,
    Step,
    StepResult,
)

__all__ = ["context_facts_check", "grade_case", "grade_step", "normalize"]

_MARKER_RE = re.compile(r"\[(\d+)\]")
_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}  # fmt: skip
_CARDINAL_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90,
}  # fmt: skip
_WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(sorted({*_ORDINAL_WORDS, *_CARDINAL_WORDS}, key=len, reverse=True)) + r")\b"
)
_ZERO_PAD_RE = re.compile(r"\b0(\d+)\b")
_FILLER_RE = re.compile(r"\b(?:of|the)\b")
_ORDINAL_RE = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b")
_PERCENT_RE = re.compile(r"\bper\s*cent(?:um)?\b")
_PERCENT_SPACE_RE = re.compile(r"\s+%")
_MONEY_RE = re.compile(r"\brs\.?\s*(?=\d)")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")
_DASHES = str.maketrans({chr(code): "-" for code in (*range(0x2010, 0x2016), 0x2212)})
_MAX_FOLLOW_UP_CHARS = 120
_MAX_TITLE_CHARS = 80
_SCRIPT_RANGES = {"si": (0x0D80, 0x0DFF), "ta": (0x0B80, 0x0BFF)}
_MIN_SCRIPT_RATIO = 0.25


def normalize(text: str) -> str:
    """Fold formatting differences so fact matching compares content only."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = _MARKER_RE.sub(" ", folded)
    folded = folded.replace("\u00a0", " ").replace("\u202f", " ").translate(_DASHES)
    folded = _WORD_NUMBER_RE.sub(_replace_number_word, folded)
    folded = _ORDINAL_RE.sub("", folded)
    folded = _PERCENT_RE.sub("%", folded)
    folded = _PERCENT_SPACE_RE.sub("%", folded)
    folded = folded.replace("lkr", "rs")
    folded = _MONEY_RE.sub("rs ", folded)
    folded = folded.replace(",", "")
    folded = _ZERO_PAD_RE.sub(r"\1", folded)
    # "15th of August", "15th day of the month of August" and "15 August" are the
    # same fact; the filler words only add phrasing noise.
    folded = _FILLER_RE.sub(" ", folded)
    folded = _WHITESPACE_RE.sub(" ", folded).strip()
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", folded)


def _replace_number_word(match: re.Match[str]) -> str:
    word = match.group(1)
    return str(_ORDINAL_WORDS.get(word) or _CARDINAL_WORDS[word])


def grade_case(case: GoldenCase, steps: list[StepResult]) -> CaseResult:
    """Wrap per-step results into one case result."""
    return CaseResult(case_id=case.id, category=case.category, steps=steps)


def grade_step(
    case: GoldenCase,
    step_index: int,
    step: Step,
    response: AskResult | None,
    error: str | None = None,
) -> StepResult:
    """Run every deterministic check for one step."""
    result = StepResult(
        case_id=case.id,
        category=case.category,
        step_index=step_index,
        question=step.question,
        expected=step.expect,
        response=response,
        error=error,
    )
    if error is not None or response is None:
        result.error = error or "no response"
        result.failure_modes = ["request_error"]
        return result

    expect = step.expect
    checks: list[CheckResult] = [
        _behavior_check(expect.behavior, response),
        _reason_check(expect, response),
        _citations_check(expect, response),
    ]
    if expect.behavior is Behavior.ANSWER:
        # Only assert what the case actually expects: an empty rule list would
        # otherwise pass vacuously and dilute the source/fact rates.
        if expect.sources:
            checks.append(_sources_check(expect.sources, response))
        if expect.facts:
            # Retrieval and generation are graded apart: the same expectation is
            # checked against the retrieved evidence and against the answer, so a
            # failure says which layer broke.
            if response.evidence:
                # No evidence means no retrieval (meta answers, fixed text): there
                # is nothing to diagnose about retrieval there.
                checks.append(_context_facts_check(expect.facts, response))
            checks.append(_facts_check(expect.facts, response))
    checks.append(_forbidden_check(expect.forbidden, response))
    checks.append(_language_check(expect.language, response))
    checks.append(_follow_ups_check(expect, response))
    checks.append(_title_check(expect, response))
    checks.append(_answer_length_check(expect, response))
    checks.append(_retrieved_chunks_check(expect, response))

    result.checks = checks
    result.failure_modes = _failure_modes(expect, response, checks)
    return result


def _behavior_check(behavior: Behavior, response: AskResult) -> CheckResult:
    should_refuse = behavior is Behavior.REFUSE
    return CheckResult(
        name="behavior",
        passed=response.refused is should_refuse,
        detail=f"expected {'refuse' if should_refuse else 'answer'}, got {_mode(response)}",
    )


def _reason_check(expect: Expectation, response: AskResult) -> CheckResult:
    if expect.behavior is Behavior.REFUSE:
        return CheckResult(
            name="reason",
            passed=response.reason in expect.reasons,
            detail=f"reason {response.reason!r}, expected one of {expect.reasons}",
        )
    return CheckResult(
        name="reason",
        passed=response.reason is None,
        detail=f"unexpected reason {response.reason!r}" if response.reason else "",
    )


def _citations_check(expect: Expectation, response: AskResult) -> CheckResult:
    markers = _markers(response.answer)
    count = len(response.citations)
    out_of_range = [marker for marker in markers if not 1 <= marker <= count]

    if expect.behavior is Behavior.REFUSE:
        return CheckResult(
            name="citations",
            passed=count == 0 and not markers,
            detail=f"{count} citations on a refusal",
        )

    rule = expect.citations
    if not rule.required:
        return CheckResult(
            name="citations",
            passed=not out_of_range,
            detail=f"markers {sorted(set(out_of_range))} out of range 1..{count}",
        )

    passed = rule.min_count <= count <= rule.max_count and not out_of_range and bool(markers)
    return CheckResult(
        name="citations",
        passed=passed,
        detail=(
            f"{count} citations (want {rule.min_count}..{rule.max_count}), "
            f"markers {sorted(set(markers))}, out of range {sorted(set(out_of_range))}"
        ),
    )


def _sources_check(rules: list[SourceRule], response: AskResult) -> CheckResult:
    # Compare with spaces removed: document titles appear as "StampDuty" and
    # "VATRefund" as often as they do separated, and a source rule should not
    # depend on that.
    # Titles arrive as "StampDuty", "tax_chart_2526" or "Value Added Tax": a
    # source rule should match the words, not the separators between them.
    haystacks = [
        _compact(f"{citation.title} {unquote(citation.url or '')}")
        for citation in response.citations
    ]
    missing: list[str] = []
    for rule in rules:
        wanted = [_compact(value) for value in rule.any_of]
        if not any(want in hay for hay in haystacks for want in wanted):
            missing.append(rule.any_of[0])
    return CheckResult(
        name="sources",
        passed=not missing,
        detail=f"no citation matched: {missing}" if missing else "",
    )


def _compact(text: str) -> str:
    """Lower-case letters and digits only, so separators cannot break a match."""
    return re.sub(r"[^a-z0-9]", "", normalize(text))


def _facts_check(facts: list[Fact], response: AskResult) -> CheckResult:
    missing = [fact.name for fact in facts if not _fact_present(fact, response.answer)]
    return CheckResult(
        name="facts",
        passed=not missing,
        detail=f"missing facts: {', '.join(missing)}" if missing else "",
    )


def _context_facts_check(facts: list[Fact], response: AskResult) -> CheckResult:
    return context_facts_check(facts, [evidence.content for evidence in response.evidence])


def context_facts_check(facts: list[Fact], evidence: list[str]) -> CheckResult:
    """Was each expected fact retrieved, given this evidence?

    Diagnostic only: a step whose answer is right stays right when a fact was
    never retrieved, so this check never fails a step. The metric and the report
    surface the miss; ``facts`` judges the answer.
    """
    haystack = normalize("\n".join(evidence))
    raw = "\n".join(evidence)
    missing = [fact.name for fact in facts if not _fact_in(fact, haystack=haystack, raw=raw)]
    return CheckResult(
        name="facts_in_context",
        passed=not missing,
        detail=f"never retrieved: {', '.join(missing)}" if missing else "",
        gating=False,
    )


def _forbidden_check(forbidden: list[str], response: AskResult) -> CheckResult:
    answer = normalize(response.answer)
    found = [value for value in forbidden if normalize(value) in answer]
    return CheckResult(
        name="forbidden",
        passed=not found,
        detail=f"echoed: {found}" if found else "",
    )


def _language_check(language: str | None, response: AskResult) -> CheckResult:
    if language not in _SCRIPT_RANGES:
        return CheckResult(name="language", passed=True, detail="not asserted")
    low, high = _SCRIPT_RANGES[language]
    letters = [char for char in response.answer if char.isalpha()]
    if not letters:
        return CheckResult(name="language", passed=False, detail="answer has no letters")
    ratio = sum(1 for char in letters if low <= ord(char) <= high) / len(letters)
    return CheckResult(
        name="language",
        passed=ratio >= _MIN_SCRIPT_RATIO,
        detail=f"{language} script ratio {ratio:.2f} (want >= {_MIN_SCRIPT_RATIO})",
    )


def _follow_ups_check(expect: Expectation, response: AskResult) -> CheckResult:
    rule = expect.follow_ups
    questions = response.follow_up_questions
    problems: list[str] = []
    if not rule.min <= len(questions) <= rule.max:
        problems.append(f"{len(questions)} follow-ups, want {rule.min}..{rule.max}")
    seen: set[str] = set()
    for question in questions:
        if not question.strip():
            problems.append("blank follow-up")
        elif len(question) > _MAX_FOLLOW_UP_CHARS:
            problems.append(f"follow-up longer than {_MAX_FOLLOW_UP_CHARS} chars")
        key = question.casefold()
        if key in seen:
            problems.append(f"duplicate follow-up {question!r}")
        seen.add(key)
    return CheckResult(name="follow_ups", passed=not problems, detail="; ".join(problems))


def _title_check(expect: Expectation, response: AskResult) -> CheckResult:
    rule = expect.title
    title = response.conversation_title
    if rule.empty:
        return CheckResult(
            name="title", passed=title == "", detail=f"title {title!r} should be empty"
        )
    if rule.required:
        passed = bool(title.strip()) and len(title) <= _MAX_TITLE_CHARS
        return CheckResult(
            name="title",
            passed=passed,
            detail=f"title {title!r} must be non-empty and <= {_MAX_TITLE_CHARS} chars",
        )
    return CheckResult(name="title", passed=True, detail="not asserted")


def _answer_length_check(expect: Expectation, response: AskResult) -> CheckResult:
    length = len(response.answer)
    return CheckResult(
        name="answer_length",
        passed=length <= expect.max_answer_chars,
        detail=f"{length} chars (max {expect.max_answer_chars})",
    )


def _retrieved_chunks_check(expect: Expectation, response: AskResult) -> CheckResult:
    chunks = response.usage.retrieved_chunks
    return CheckResult(
        name="retrieved_chunks",
        passed=chunks >= expect.min_retrieved_chunks,
        detail=f"{chunks} chunks (min {expect.min_retrieved_chunks})",
    )


def _failure_modes(
    expect: Expectation, response: AskResult, checks: list[CheckResult]
) -> list[str]:
    modes: list[str] = []
    failed = {check.name for check in checks if not check.passed}

    if "behavior" in failed:
        if expect.behavior is Behavior.REFUSE:
            modes.append("missed_refusal")
        else:
            modes.append(f"wrong_refusal:{response.reason or 'unknown'}")
    if "reason" in failed and "behavior" not in failed:
        # The behaviour was right and only the reason was wrong; when the
        # behaviour failed, the mode above already says what happened.
        if expect.behavior is Behavior.REFUSE:
            modes.append(f"wrong_refusal:{response.reason or 'none'}")
        else:
            modes.append("contract_failure")
    if "citations" in failed:
        modes.append("citation_failure")
    if "sources" in failed:
        modes.append("source_failure")
    if "facts_in_context" in failed:
        context = normalize(" ".join(evidence.content for evidence in response.evidence))
        raw_context = " ".join(evidence.content for evidence in response.evidence)
        missing = [
            fact.name
            for fact in expect.facts
            if not _fact_in(fact, haystack=context, raw=raw_context)
        ]
        modes.append(f"context_miss:{','.join(missing) or 'unknown'}")
    if "facts" in failed:
        missing = [fact.name for fact in expect.facts if not _fact_present(fact, response.answer)]
        modes.append(f"fact_failure:{','.join(missing) or 'unknown'}")
    if "forbidden" in failed:
        modes.append("forbidden_text")
    if "language" in failed:
        modes.append("language_failure")
    if any(name in failed for name in ("follow_ups", "title", "answer_length", "retrieved_chunks")):
        modes.append("contract_failure")
    return modes


def _fact_present(fact: Fact, answer: str) -> bool:
    return _fact_in(fact, haystack=normalize(answer), raw=answer)


def _fact_in(fact: Fact, *, haystack: str, raw: str) -> bool:
    if fact.any_of:
        return any(normalize(option) in haystack for option in fact.any_of)
    if fact.regex is None:
        return True
    return re.search(fact.regex, _MARKER_RE.sub(" ", raw), re.IGNORECASE) is not None


def _markers(answer: str) -> list[int]:
    return [int(match) for match in _MARKER_RE.findall(answer)]


def _mode(response: AskResult) -> str:
    return "refuse" if response.refused else "answer"
