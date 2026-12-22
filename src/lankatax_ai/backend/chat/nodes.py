"""Ask graph nodes: guardrails, query condensing, retrieval and answering."""

from __future__ import annotations

import logging
import re
import time

from langchain_core.language_models import BaseChatModel

from lankatax_ai.backend.chat import progress
from lankatax_ai.backend.chat.constants import (
    AUTHOR_ANSWER,
    DEFAULT_REFUSAL,
    HISTORY_CHAR_LIMIT,
    META_ANSWER,
    REFUSAL_MESSAGES,
    STRICT_SUFFIX,
)
from lankatax_ai.backend.chat.schemas import AnswerDraft, CondensedQuestion
from lankatax_ai.backend.chat.types import AskState, SearchRunner
from lankatax_ai.backend.guardrails.input_validator import InputValidator
from lankatax_ai.backend.guardrails.output_checker import OutputChecker
from lankatax_ai.backend.guardrails.types import (
    GuardrailReason,
    InputGuardResult,
    InputVerdict,
    OutputGuardResult,
    OutputVerdict,
)
from lankatax_ai.backend.memory.types import Turn
from lankatax_ai.backend.rag.evidence import Evidence
from lankatax_ai.backend.rag.prompts import get_prompt

__all__ = ["AskNodes"]

logger = logging.getLogger(__name__)

_AUTHOR_RE = re.compile(
    r"\b(?:who\s+(?:made|created|built|developed|designed|wrote|coded)\s+"
    r"(?:you|this|lankatax)|who(?:'s|\s+is)\s+behind\s+(?:you|this|lankatax)|"
    r"(?:your|the)\s+(?:creator|author|developer|maker|owner)|"
    r"who\s+owns\s+(?:you|this))\b",
    re.IGNORECASE,
)


def _history_text(history: list[Turn], limit_chars: int = HISTORY_CHAR_LIMIT) -> str:
    text = "\n".join(f"{turn.role}: {turn.content}" for turn in history)
    return text[-limit_chars:]


def _timings(state: AskState, stage: str, started: float) -> dict[str, int]:
    timings = dict(state.get("timings") or {})
    timings[stage] = int((time.perf_counter() - started) * 1000)
    return timings


def _strict_suffix(state: AskState) -> str:
    """Strict retry instruction, naming the sentences the guard rejected."""
    guard = state.get("output_guard")
    claims = getattr(guard, "unsupported", ()) if guard is not None else ()
    if not claims:
        return STRICT_SUFFIX
    bullets = "\n".join(f"- {claim}" for claim in claims)
    return (
        f"{STRICT_SUFFIX}\n\nThe previous draft made these statements, which the "
        "retrieved documents do not support. Rewrite the answer so every clause is "
        "stated explicitly in the context and cites the block that states it: keep "
        "the clauses that are supported, and re-cite or remove only the unsupported "
        f"parts.\n{bullets}"
    )


def _usage(state: AskState, calls: int = 0) -> dict[str, int]:
    usage = dict(state.get("usage") or {})
    usage["llm_calls"] = usage.get("llm_calls", 0) + calls
    return usage


def _report_retrieved(evidence: Evidence) -> None:
    passages = len(evidence.chunks)
    documents = len({str(chunk.document_id) for chunk in evidence.chunks})
    if passages == 0:
        label = progress.RETRIEVE_DONE_NONE
    else:
        label = progress.RETRIEVE_DONE.format(
            passages=progress.plural(passages, "passage"),
            documents=progress.plural(documents, "document"),
        )
    progress.report("retrieve", "done", label, passages=passages, documents=documents)


def _report_checked(result: OutputGuardResult, *, retried: bool) -> None:
    # Only talk about claims and sources when a model actually compared them.
    retrying = result.verdict is OutputVerdict.retry and not retried
    if result.grounding_checked:
        if result.verdict is OutputVerdict.ok:
            label = progress.GUARD_OUTPUT_OK
        elif retrying:
            label = progress.GUARD_OUTPUT_RETRY
        else:
            label = progress.GUARD_OUTPUT_REFUSED
    elif result.verdict is OutputVerdict.ok:
        label = progress.GUARD_OUTPUT_UNCHECKED
    elif retrying:
        label = progress.GUARD_OUTPUT_FORMAT_RETRY
    else:
        label = progress.GUARD_OUTPUT_FORMAT_FAILED
    progress.report("guard_output", "done", label)


class AskNodes:
    """Node implementations bound to one model, search runner and config."""

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        search: SearchRunner,
        min_score: float,
        guard_input: bool,
        guard_output: bool,
        input_validator: InputValidator | None = None,
        output_checker: OutputChecker | None = None,
        answer_prompt_version: str | None = None,
        condense_prompt_version: str | None = None,
    ) -> None:
        self._search = search
        self._min_score = min_score
        self._guard_input = guard_input
        self._guard_output = guard_output
        self._input_validator = input_validator
        self._output_checker = output_checker
        self._answer_prompt = get_prompt("answer", version=answer_prompt_version)
        self._condense_prompt = get_prompt("condense", version=condense_prompt_version)
        self._answer_llm = llm.with_structured_output(AnswerDraft)
        self._condense_llm = llm.with_structured_output(CondensedQuestion)

    async def guard_input(self, state: AskState) -> AskState:
        started = time.perf_counter()
        question = state["question"]
        update: AskState = {
            "question": question,
            "standalone_query": question,
            "timings": _timings(state, "guard_input", started),
        }
        if not self._guard_input or self._input_validator is None:
            return update

        progress.report("guard_input", "active", progress.GUARD_INPUT_ACTIVE)
        result: InputGuardResult = await self._input_validator.validate(
            question, history=_history_text(state.get("history") or [])
        )
        if result.verdict is not InputVerdict.refuse:
            progress.report(
                "guard_input",
                "done",
                progress.GUARD_INPUT_DONE if result.classified else progress.GUARD_INPUT_UNCHECKED,
            )
        update["input_guard"] = result
        update["question"] = result.question or question
        update["standalone_query"] = result.question or question
        update["usage"] = _usage(state, calls=1)
        if result.verdict is InputVerdict.refuse:
            update["refused"] = True
            update["reason"] = result.reason
        elif result.meta:
            update["meta"] = True
        return update

    async def condense(self, state: AskState) -> AskState:
        started = time.perf_counter()
        history = state.get("history") or []
        question = state.get("question") or state["question"]
        if not history:
            return {
                "standalone_query": question,
                "timings": _timings(state, "condense", started),
            }

        progress.report("condense", "active", progress.CONDENSE_ACTIVE)
        try:
            messages = self._condense_prompt.format_messages(
                history=_history_text(history),
                question=question,
            )
            raw = await self._condense_llm.ainvoke(messages)
            parsed = CondensedQuestion.model_validate(raw)
            query = parsed.question.strip() or question
            progress.report("condense", "done", progress.CONDENSE_DONE)
        except Exception:
            logger.warning("Question condensing failed; using the raw question", exc_info=True)
            query = question
            progress.report("condense", "done", progress.CONDENSE_SKIPPED)

        return {
            "standalone_query": query,
            "usage": _usage(state, calls=1),
            "timings": _timings(state, "condense", started),
        }

    async def retrieve(self, state: AskState) -> AskState:
        started = time.perf_counter()
        corpus_size = state.get("corpus_size") or 0
        if corpus_size > 0:
            progress.report(
                "retrieve",
                "active",
                progress.RETRIEVE_ACTIVE_SIZED.format(documents=corpus_size),
                documents=corpus_size,
            )
        else:
            progress.report("retrieve", "active", progress.RETRIEVE_ACTIVE)
        outcome = await self._search(state.get("standalone_query") or state["question"])
        evidence = Evidence(tuple(outcome.results))
        _report_retrieved(evidence)
        # Retrieval order is citation order: block [1] is results[0], always.
        return {
            "evidence": evidence,
            "timings": _timings(state, "retrieve", started),
        }

    async def assess_context(self, state: AskState) -> AskState:
        started = time.perf_counter()
        evidence = state.get("evidence")
        timings = _timings(state, "assess_context", started)

        if not evidence or not evidence.text.strip():
            return {
                "refused": True,
                "reason": GuardrailReason.insufficient_context,
                "timings": timings,
            }

        if evidence.best_score < self._min_score:
            return {
                "refused": True,
                "reason": GuardrailReason.insufficient_context,
                "timings": timings,
            }

        return {"timings": timings}

    async def answer(self, state: AskState) -> AskState:
        return await self._answer(state, strict=False)

    async def answer_strict(self, state: AskState) -> AskState:
        return await self._answer(state, strict=True)

    async def _answer(self, state: AskState, *, strict: bool) -> AskState:
        started = time.perf_counter()
        question = state.get("question") or state["question"]
        if strict:
            question = f"{question}{_strict_suffix(state)}"

        evidence = state.get("evidence") or Evidence()
        messages = self._answer_prompt.format_messages(
            question=question,
            context=evidence.text,
            history=_history_text(state.get("history") or []),
        )
        progress.report(
            "answer",
            "active",
            progress.ANSWER_STRICT_ACTIVE if strict else progress.ANSWER_ACTIVE,
        )
        raw = await self._answer_llm.ainvoke(messages)
        draft = AnswerDraft.model_validate(raw)
        if not draft.insufficient_context:
            progress.report(
                "answer",
                "done",
                progress.ANSWER_STRICT_DONE if strict else progress.ANSWER_DONE,
            )

        update: AskState = {
            "draft": draft,
            "answer": draft.answer.strip(),
            "attempts": state.get("attempts", 0) + (1 if strict else 0),
            "usage": _usage(state, calls=1),
            "timings": _timings(state, "answer", started),
        }
        if draft.insufficient_context:
            update["refused"] = True
            update["reason"] = GuardrailReason.insufficient_context
        return update

    async def guard_output(self, state: AskState) -> AskState:
        started = time.perf_counter()
        answer = state.get("answer") or ""
        timings = _timings(state, "guard_output", started)

        if state.get("refused"):
            return {"timings": timings}
        if not self._guard_output or self._output_checker is None:
            return {
                "output_guard": OutputGuardResult(OutputVerdict.ok, answer=answer),
                "timings": timings,
            }

        evidence = state.get("evidence") or Evidence()
        progress.report("guard_output", "active", progress.GUARD_OUTPUT_ACTIVE)
        result = await self._output_checker.check(
            question=state.get("question") or "",
            answer=answer,
            context=evidence.text,
            citation_count=len(evidence.chunks),
        )
        _report_checked(result, retried=state.get("attempts", 0) >= 1)
        update: AskState = {
            "output_guard": result,
            "answer": result.answer or answer,
            "usage": _usage(state, calls=1),
            "timings": timings,
        }
        if result.verdict is OutputVerdict.refuse:
            update["refused"] = True
            update["reason"] = result.reason
        elif result.verdict is OutputVerdict.retry and state.get("attempts", 0) >= 1:
            # One corrective attempt is the budget; never ship a guessed answer.
            update["refused"] = True
            update["reason"] = result.reason or GuardrailReason.ungrounded
        return update

    async def meta(self, state: AskState) -> AskState:
        """Answer identity/capability questions from a fixed description.

        No retrieval or model call: the same text for every caller, no citations,
        and nothing that could drift from what the product actually does.
        """
        started = time.perf_counter()
        question = state.get("question") or ""
        answer = AUTHOR_ANSWER if _AUTHOR_RE.search(question) else META_ANSWER
        return {
            "answer": answer,
            "refused": False,
            "timings": _timings(state, "meta", started),
        }

    async def refuse(self, state: AskState) -> AskState:
        started = time.perf_counter()
        reason = state.get("reason")
        return {
            "answer": REFUSAL_MESSAGES.get(reason, DEFAULT_REFUSAL) if reason else DEFAULT_REFUSAL,
            "refused": True,
            "reason": reason,
            "timings": _timings(state, "refuse", started),
        }

    async def finalize(self, state: AskState) -> AskState:
        started = time.perf_counter()
        return {
            "refused": False,
            "timings": _timings(state, "finalize", started),
        }
