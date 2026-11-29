"""Output guardrails: citation integrity, grounding and safety checks.

The checker never decides the final refusal text; it reports ``retry`` or
``refuse`` so the orchestration layer can make one corrective attempt before
falling back to a safe refusal.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel

from lankatax_ai.backend.guardrails import limits
from lankatax_ai.backend.guardrails.constants import (
    CITATION_RE,
    CLAIM_STOPWORDS,
    DANGEROUS_HTML_RE,
)
from lankatax_ai.backend.guardrails.input_validator import redact_pii
from lankatax_ai.backend.guardrails.types import (
    GroundingCheck,
    GuardrailReason,
    OutputGuardResult,
    OutputVerdict,
)
from lankatax_ai.backend.rag.prompts import get_prompt

__all__ = ["OutputChecker", "claim_text", "split_sentences"]

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
#: Clause boundaries inside a sentence: lists and coordinating conjunctions.
_CLAUSE_RE = re.compile(r"[;:]|,?\s+(?:and|but|while|whereas)\s+", re.IGNORECASE)
_TERM_RE = re.compile(r"[a-z][a-z0-9-]{2,}")

#: Fraction of a sentence's claim terms that must appear in the cited chunks.
_MIN_SOURCE_COVERAGE = 0.8

#: Clauses with fewer claim terms are too short for the ratio to mean anything.
_MIN_CLAIM_TERMS = 3


class OutputChecker:
    """Check one drafted answer before it reaches the caller."""

    def __init__(
        self,
        *,
        llm: BaseChatModel | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self._prompt = get_prompt("guard_output", version=prompt_version) if llm else None
        self._structured = llm.with_structured_output(GroundingCheck) if llm is not None else None

    async def check(
        self,
        *,
        question: str,
        answer: str,
        context: str,
        citation_count: int,
        sources: Sequence[str] = (),
    ) -> OutputGuardResult:
        sanitized = redact_pii(answer.strip())
        if not sanitized:
            return OutputGuardResult(OutputVerdict.refuse, GuardrailReason.empty)

        if len(sanitized) > limits.MAX_ANSWER_CHARS:
            return OutputGuardResult(
                OutputVerdict.refuse,
                GuardrailReason.too_long,
                detail=f"answer over {limits.MAX_ANSWER_CHARS} characters",
            )

        if DANGEROUS_HTML_RE.search(sanitized):
            return OutputGuardResult(
                OutputVerdict.refuse,
                GuardrailReason.unsafe,
                detail="answer contains raw HTML",
            )

        invalid = [
            number
            for number in (int(match) for match in CITATION_RE.findall(sanitized))
            if number < 1 or number > citation_count
        ]
        if invalid:
            return OutputGuardResult(
                OutputVerdict.retry,
                GuardrailReason.ungrounded,
                answer=sanitized,
                detail=f"unknown citation numbers: {sorted(set(invalid))}",
            )

        unsupported = _sentences_without_source_terms(sanitized, sources, question)
        if unsupported:
            return OutputGuardResult(
                OutputVerdict.retry,
                GuardrailReason.ungrounded,
                answer=sanitized,
                unsupported=tuple(unsupported),
                detail="sentences are not supported by the chunks they cite",
            )

        if self._structured is None or self._prompt is None:
            return OutputGuardResult(OutputVerdict.ok, answer=sanitized)

        try:
            messages = self._prompt.format_messages(
                question=question,
                answer=sanitized,
                context=context,
            )
            raw = await self._structured.ainvoke(messages)
            grounding = GroundingCheck.model_validate(raw)
        except Exception:
            logger.warning("Output guard classifier failed; accepting the answer", exc_info=True)
            return OutputGuardResult(OutputVerdict.ok, answer=sanitized)

        if not grounding.grounded:
            return OutputGuardResult(
                OutputVerdict.retry,
                GuardrailReason.ungrounded,
                answer=sanitized,
                unsupported=tuple(grounding.unsupported_claims),
                detail=grounding.reason,
            )

        return OutputGuardResult(OutputVerdict.ok, answer=sanitized)


def split_sentences(answer: str) -> list[str]:
    """Split an answer into sentences, keeping the text otherwise intact."""
    return [part for part in _SENTENCE_RE.split(answer) if part.strip()]


def claim_text(sentence: str) -> str:
    """Sentence text with citation markers, stray spacing and trailing dots removed."""
    return " ".join(CITATION_RE.sub("", sentence).split()).rstrip(" .")


def _stem(term: str) -> str:
    """Crude plural/tense folding so ``sheets`` matches ``sheet``."""
    for suffix in ("ing", "ed", "es", "s"):
        if term.endswith(suffix) and len(term) - len(suffix) >= 4:
            term = term[: -len(suffix)]
            break
    if len(term) > 4 and term[-1] == term[-2] and term[-1] not in "aeiou":
        term = term[:-1]
    return term


def _terms(text: str) -> set[str]:
    return {_stem(match) for match in _TERM_RE.findall(text.lower())}


def _claim_terms(text: str) -> set[str]:
    return {term for term in _terms(text) if len(term) >= 4 and term not in CLAIM_STOPWORDS}


def _sentences_without_source_terms(
    answer: str, sources: Sequence[str], question: str = ""
) -> list[str]:
    """Sentences whose own words are largely absent from the chunks they cite.

    Terms already used in the question are ignored: repeating the question is
    not a claim. A sentence is judged against the chunks it actually cites, so a
    statement that is true on some other page still fails until it is re-cited to
    that page. A sentence is flagged when fewer than ``_MIN_SOURCE_COVERAGE`` of
    its remaining content words appear in the cited chunks, which catches
    statements that only share generic words ("employer", "required") with the
    sources while inventing the substance (for example, inferring an obligation
    from a table-of-contents heading).
    """
    if not sources:
        return []
    all_terms = set().union(*(_terms(source) for source in sources))
    question_terms = _terms(question)
    unsupported: list[str] = []
    for sentence in split_sentences(answer):
        cleared = claim_text(sentence)
        cited = [
            sources[number - 1]
            for number in (int(match) for match in CITATION_RE.findall(sentence))
            if 1 <= number <= len(sources)
        ]
        pool = set().union(*(_terms(source) for source in cited)) if cited else all_terms
        # Check clauses separately: one supported clause must not carry an
        # unsupported one just because the union of the citations looks full.
        for clause in _CLAUSE_RE.split(cleared):
            claimed = _claim_terms(clause) - question_terms
            if len(claimed) < _MIN_CLAIM_TERMS:
                continue
            if len(claimed & pool) / len(claimed) < _MIN_SOURCE_COVERAGE:
                unsupported.append(cleared)
                break
    return unsupported
