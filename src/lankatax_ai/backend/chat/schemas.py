"""Structured outputs used by the ask graph."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["AnswerDraft", "CondensedQuestion"]


class AnswerDraft(BaseModel):
    """The model's answer. Citations live in the text, as ``[n]`` markers."""

    answer: str = Field(description="Grounded answer with [n] citations, or a refusal")
    insufficient_context: bool = Field(
        default=False,
        description="True when the context does not contain the answer",
    )


class CondensedQuestion(BaseModel):
    """A follow-up question rewritten as a standalone search query."""

    question: str = Field(description="Self-contained search query")
