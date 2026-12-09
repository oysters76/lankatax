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
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description=(
            "Two or three questions the user might ask next about the same topic; "
            "empty when the context is insufficient"
        ),
    )
    conversation_title: str = Field(
        default="",
        description="Short title for the conversation, in the answer's language",
    )


class CondensedQuestion(BaseModel):
    """A follow-up question rewritten as a standalone search query."""

    question: str = Field(description="Self-contained search query")
