"""RAGAS scoring for one case, built on the 0.4 metric collections API.

RAGAS is an optional dependency: every import happens inside ``RagasScorers``
so ``eval validate``, ``eval list`` and ``eval run --no-ragas`` work without the
``eval`` dependency group installed.
"""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any, cast

from lankatax_ai.backend.config import settings
from lankatax_ai.eval.types import CaseResult, GoldenCase, RagasScores, StepResult

__all__ = ["RagasScorers", "strip_citations"]

_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "factual_correctness",
    "context_precision",
    "context_recall",
)


class RagasScorers:
    """The five golden-set RAGAS metrics, sharing one LLM and embedding client."""

    def __init__(
        self,
        *,
        model: str,
        embedding_model: str,
        timeout: float,
        max_retries: int,
    ) -> None:
        from openai import AsyncOpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            FactualCorrectness,
            Faithfulness,
        )

        client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=timeout,
            max_retries=max_retries,
        )
        llm = llm_factory(model, client=client)
        # ``embedding_factory`` is typed as the legacy/new union; the OpenAI
        # provider always builds the new interface, which is what 0.4 metrics take.
        embeddings = cast(Any, embedding_factory("openai", model=embedding_model, client=client))

        # Kept as ``Any``: each ragas metric has its own keyword-only signature,
        # and the stubs expose those narrower methods instead of a common protocol.
        self._faithfulness: Any = Faithfulness(llm=llm)
        self._answer_relevancy: Any = AnswerRelevancy(llm=llm, embeddings=embeddings)
        self._factual_correctness: Any = FactualCorrectness(llm=llm)
        self._context_precision: Any = ContextPrecision(llm=llm)
        self._context_recall: Any = ContextRecall(llm=llm)

    async def score_case(self, case: GoldenCase, result: CaseResult) -> RagasScores | None:
        """Score one answered case; ``None`` when the case opts out of RAGAS."""
        if not case.ragas:
            return None

        payload = _inputs(case, result)
        if isinstance(payload, str):
            return RagasScores(errors=[f"ragas skipped: {payload}"])

        question, response, reference, contexts = payload
        outcomes = await asyncio.gather(
            self._faithfulness.ascore(
                user_input=question, response=response, retrieved_contexts=contexts
            ),
            self._answer_relevancy.ascore(user_input=question, response=response),
            self._factual_correctness.ascore(response=response, reference=reference),
            self._context_precision.ascore(
                user_input=question, reference=reference, retrieved_contexts=contexts
            ),
            self._context_recall.ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            ),
            return_exceptions=True,
        )

        scores = RagasScores()
        for name, outcome in zip(_METRICS, outcomes, strict=True):
            value, error = _value_of(outcome)
            if error is not None:
                scores.errors.append(f"{name}: {error}")
            setattr(scores, name, value)
        return scores


_CITATION_RE = re.compile(r"\s*\[\d+\]")


def strip_citations(answer: str) -> str:
    """Drop ``[n]`` markers: RAGAS judges prose, not citation numbering."""
    return _CITATION_RE.sub("", answer)


def _inputs(case: GoldenCase, result: CaseResult) -> tuple[str, str, str, list[str]] | str:
    """Build RAGAS inputs, or a reason the case cannot be scored."""
    if any(step.error is not None for step in result.steps):
        return "request error"
    if len(result.steps) != len(case.steps):
        return "missing steps"
    if not any(step.reference_answer for step in case.steps):
        return "no reference answer"
    if any(_refused(step) for step in result.steps):
        return "refused step"
    if not any(_answer(step) for step in result.steps):
        return "empty answer"

    question = "\n".join(step.question for step in case.steps)
    response = "\n".join(_answer(step) for step in result.steps if _answer(step))
    reference = "\n".join(step.reference_answer for step in case.steps if step.reference_answer)
    contexts = list(
        dict.fromkeys(
            evidence.content
            for step in result.steps
            if step.response is not None
            for evidence in step.response.evidence
            if evidence.content.strip()
        )
    )
    if not contexts:
        return "no evidence"
    return question, response, reference, contexts


def _refused(step: StepResult) -> bool:
    return step.response is not None and step.response.refused


def _answer(step: StepResult) -> str:
    if step.response is None or step.response.refused:
        return ""
    return strip_citations(step.response.answer).strip()


def _value_of(outcome: Any) -> tuple[float | None, str | None]:
    if isinstance(outcome, BaseException):
        return None, f"{type(outcome).__name__}: {outcome}"
    value = getattr(outcome, "value", outcome)
    if value is None:
        return None, "no value"
    try:
        number = float(value)
    except TypeError:
        return None, f"non-numeric value {value!r}"
    except ValueError:
        return None, f"non-numeric value {value!r}"
    if math.isnan(number):
        return None, "nan"
    return min(1.0, max(0.0, number)), None
