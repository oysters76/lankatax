"""Run one golden case through the API and grade every step."""

from __future__ import annotations

import logging

from lankatax_ai.eval.client import EvalClient
from lankatax_ai.eval.errors import EvalApiError, EvalRateLimitError
from lankatax_ai.eval.graders import grade_case, grade_step
from lankatax_ai.eval.types import AskResult, CaseResult, GoldenCase, StepResult

__all__ = ["evaluate_case"]

logger = logging.getLogger(__name__)


async def evaluate_case(case: GoldenCase, client: EvalClient) -> CaseResult:
    """Ask every step in order, reusing the conversation, and grade the answers.

    A request failure stops the remaining steps: they would ask the same broken
    endpoint, and a partially answered multi-turn case is not gradable anyway.
    ``EvalRateLimitError`` is never swallowed; it aborts the whole sweep.
    """
    results: list[StepResult] = []
    conversation_id: str | None = None

    for index, step in enumerate(case.steps):
        response: AskResult | None = None
        error: str | None = None
        try:
            response = await client.ask(step.question, conversation_id=conversation_id)
            conversation_id = response.conversation_id or conversation_id
        except EvalRateLimitError:
            raise
        except EvalApiError as failure:
            error = f"{failure.code}: {failure.detail}"
            logger.warning("case %s step %s failed: %s", case.id, index, error)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
            logger.exception("case %s step %s raised", case.id, index)

        results.append(grade_step(case, index, step, response, error))
        if error is not None:
            break

    return grade_case(case, results)
