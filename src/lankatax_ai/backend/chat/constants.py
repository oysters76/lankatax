"""Fixed chat data: refusal texts and prompt guidance."""

from __future__ import annotations

from lankatax_ai.backend.guardrails.types import GuardrailReason

__all__ = [
    "AUTHOR_ANSWER",
    "DEFAULT_REFUSAL",
    "HISTORY_CHAR_LIMIT",
    "META_ANSWER",
    "REFUSAL_MESSAGES",
    "STRICT_SUFFIX",
]

META_ANSWER = (
    "I'm LankaTax, an AI assistant for Sri Lankan taxation and IRD procedures. "
    "I answer only from a fixed corpus of IRD documents, cite the passages I use, "
    "and refuse when those documents don't cover the question. I can help with "
    "income tax, PAYE/APIT, VAT, SSCL, capital gains, stamp duty, tax registration, "
    "filings, payments, refunds, penalties, and the records you must keep for tax "
    "purposes. I'm not a tax adviser; for decisions about your own return, confirm "
    "with the IRD or a qualified professional."
)

AUTHOR_ANSWER = (
    "I was built by Risira Nissanka, a senior GenAI engineer. He designs and ships "
    "retrieval-augmented systems with citation grounding, guardrails and evals; "
    "LankaTax is one of them. More about his work: https://risira.dev"
)

REFUSAL_MESSAGES: dict[GuardrailReason, str] = {
    GuardrailReason.off_topic: (
        "I can only answer questions about Sri Lankan taxation and IRD procedures."
    ),
    GuardrailReason.injection: "I can't help with that request.",
    GuardrailReason.unsafe: "I can't help with that request.",
    GuardrailReason.pii: "Please remove personal identifiers and ask again.",
    GuardrailReason.empty: "Please ask a question about Sri Lankan tax.",
    GuardrailReason.too_long: "That question is too long. Please shorten it and try again.",
    GuardrailReason.insufficient_context: (
        "I couldn't find enough in the Sri Lankan tax documents to answer that. "
        "Try rephrasing, or ask about a specific tax type such as PAYE, VAT or income tax."
    ),
    GuardrailReason.ungrounded: (
        "I couldn't produce an answer that is fully supported by the available "
        "documents. Try a more specific question."
    ),
    GuardrailReason.rate_limited: "You're asking too quickly. Please wait a moment.",
}

DEFAULT_REFUSAL = "I can't answer that from the available tax documents."

STRICT_SUFFIX = (
    "\n\nOnly state facts that appear explicitly in the retrieved context and cite "
    "each one. Headings, section titles and table-of-contents entries are not "
    "evidence; do not infer requirements from them. If the context does not support "
    "an answer, say the documents do not cover it."
)

HISTORY_CHAR_LIMIT = 4000
