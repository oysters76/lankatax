"""Citation snippets: the evidence a caller sees beside an answer.

A snippet must never cut a word, should end at a sentence when one is near, and
should show the part of the chunk that matches the question rather than the
chunk's first bytes. Truncation is reported so the transport can trail it off.
"""

from __future__ import annotations

import dataclasses
import re

__all__ = ["DEFAULT_LIMIT", "Snippet", "make_snippet"]

DEFAULT_LIMIT = 200
_MAX_VALUE_OVERFLOW = 24

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

# A sentence ends at punctuation followed by a capitalised word. "Rs. 1,800,000"
# and "No. 5" do not split because digits are not sentence starts. Sinhala
# (U+0D80-U+0DFF) and Tamil (U+0B80-U+0BFF) have no case, so their letters are
# accepted as starts too.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u0D80-\u0DFF\u0B80-\u0BFF\"'(])")
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z\u0D80-\u0DFF\u0B80-\u0BFF\"'(]|$)")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class Snippet:
    """One excerpt and whether it is shorter than the source chunk."""

    text: str
    truncated: bool


def make_snippet(
    content: str,
    *,
    limit: int = DEFAULT_LIMIT,
    focus: str | None = None,
) -> Snippet:
    """Return a clean excerpt of ``content``, preferring the ``focus`` passage.

    ``limit`` counts characters of the normalised text. The excerpt ends on a
    sentence when one lands past half the limit, otherwise on a word boundary;
    text with no spaces (some scripts) falls back to a hard cut at ``limit``.
    """
    if limit < 1:
        raise ValueError("limit must be positive")

    text = _normalise(content)
    if not text:
        return Snippet("", False)
    if len(text) <= limit:
        return Snippet(text, False)

    if focus:
        focused = _focused_excerpt(text, focus, limit)
        if focused is not None:
            excerpt, _ = _truncate(focused, limit)
            return Snippet(excerpt, excerpt != text)

    excerpt, _ = _truncate(text, limit)
    return Snippet(excerpt, True)


def _normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut ``text`` to ``limit`` without splitting a word; prefer a sentence.

    When the cut lands right before a figure ("... is Rs. | 1,800,000"), the
    figure is kept: trailing off inside a value reads as if it were missing.
    """
    if len(text) <= limit:
        return text, False

    cut: int | None = None
    for match in _SENTENCE_END.finditer(text):
        if match.end() > limit:
            break
        cut = match.end()
    if cut is not None and cut >= limit // 2:
        return text[:cut].rstrip(), True

    window = text[:limit]
    space = window.rfind(" ")
    if space >= limit // 3:
        value = text[space + 1 :].split(" ", 1)[0]
        if value[:1].isdigit() and len(value) <= _MAX_VALUE_OVERFLOW:
            return text[: space + 1 + len(value)].rstrip(), True
        return window[:space].rstrip(" ,;:-–—"), True
    return window.rstrip(), True


def _focused_excerpt(text: str, focus: str, limit: int) -> str | None:
    """Return sentences around the best match for ``focus``, or ``None``.

    ``None`` means "no useful match": the caller should fall back to the head
    of the chunk rather than show an arbitrary middle sentence.
    """
    terms = _terms(focus)
    if not terms:
        return None

    sentences = [part.strip() for part in _SENTENCE_BREAK.split(text) if part.strip()]
    if len(sentences) < 2:
        return None

    scores = [len(terms & _terms(sentence)) for sentence in sentences]
    best = max(range(len(scores)), key=scores.__getitem__)
    if scores[best] == 0:
        return None

    # One sentence of lead-in helps a passage read as evidence, but never at the
    # cost of exceeding the limit or dropping the matched sentence.
    candidate = " ".join(sentences[max(0, best - 1) : best + 2])
    if len(candidate) > limit:
        candidate = " ".join(sentences[best : best + 2])
    if len(candidate) > limit:
        candidate = sentences[best]
    return candidate


def _terms(text: str) -> set[str]:
    return {
        word for word in _WORD.findall(text.casefold()) if len(word) >= 3 and word not in _STOPWORDS
    }
