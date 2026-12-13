"""Prefer current, authoritative sources when ordering retrieved chunks.

The IRD corpus holds superseded material next to the current pages: a 2006
gazette, a 2017 Act and the 2025/2026 chart all describe stamp duty, corporate
tax and VAT. Vector similarity cannot tell them apart, so a small bounded prior
promotes the current document and demotes the ones it supersedes. The
adjustment is intentionally small: relevance still dominates, and the prior only
breaks near-ties between documents that say different things.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from datetime import datetime

from lankatax_ai.backend.rag.types import RetrievalResult

__all__ = [
    "SourcePrior",
    "apply_lexical_prior",
    "apply_source_prior",
    "diversify",
    "document_year",
    "prefer_fresh",
    "publication_year",
    "trim_weak",
]

_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_PAGE_KINDS = {"page"}


@dataclasses.dataclass(frozen=True, slots=True)
class SourcePrior:
    """How much to favour current documents and IRD pages."""

    current_year: int
    page_bonus: float = 0.04
    recent_bonus: float = 0.02
    stale_penalty: float = 0.03
    stale_after_years: int = 5
    max_score: float = 1.0

    @property
    def stale_before(self) -> int:
        return self.current_year - self.stale_after_years

    def adjustment(self, result: RetrievalResult) -> float:
        """The bonus or penalty for one result, given its metadata."""
        bonus = 0.0
        if str(result.metadata.get("document_kind") or "") in _PAGE_KINDS:
            bonus += self.page_bonus
        year = document_year(result)
        if year is not None:
            if year >= self.current_year - 1:
                bonus += self.recent_bonus
            elif year <= self.stale_before:
                bonus -= self.stale_penalty
        return bonus


def document_year(result: RetrievalResult) -> int | None:
    """The published year when known, else the year in the title or URL."""
    published = result.metadata.get("published_at")
    if isinstance(published, datetime):
        return published.year
    if isinstance(published, str):
        parsed = _YEAR_RE.search(published)
        if parsed:
            return int(parsed.group(1))
    title = str(result.metadata.get("document_title") or "")
    url = str(result.metadata.get("url") or result.metadata.get("from_url") or "")
    years = [int(match.group(1)) for match in _YEAR_RE.finditer(f"{title} {url}")]
    return max(years) if years else None


def apply_source_prior(
    results: Sequence[RetrievalResult], prior: SourcePrior
) -> list[RetrievalResult]:
    """Rescore and reorder results, keeping the adjustment bounded in [0, 1]."""
    rescored = [
        dataclasses.replace(
            result,
            score=min(prior.max_score, max(0.0, result.score + prior.adjustment(result))),
        )
        for result in results
    ]
    return sorted(rescored, key=lambda result: result.score, reverse=True)


def trim_weak(
    results: Sequence[RetrievalResult], *, floor_ratio: float, absolute_floor: float = 0.0
) -> list[RetrievalResult]:
    """Drop results far below the best hit.

    A fixed ``min_score`` cannot know how good the best hit was for this query;
    a relative floor keeps the weak tail (annual reports, unrelated gazettes) out
    of the context the generator cites.
    """
    if not results or floor_ratio <= 0:
        return list(results)
    floor = max(absolute_floor, max(result.score for result in results) * floor_ratio)
    return [result for result in results if result.score >= floor]


def diversify(
    results: Sequence[RetrievalResult], *, max_per_document: int, top_k: int | None = None
) -> list[RetrievalResult]:
    """Keep at most ``max_per_document`` chunks per document.

    Near-duplicate chunks from one document otherwise fill every slot, so a
    second, relevant document never reaches the model.
    """
    if max_per_document <= 0:
        return list(results)[:top_k] if top_k else list(results)
    seen: dict[object, int] = {}
    kept: list[RetrievalResult] = []
    for result in results:
        used = seen.get(result.document_id, 0)
        if used >= max_per_document:
            continue
        seen[result.document_id] = used + 1
        kept.append(result)
        if top_k is not None and len(kept) >= top_k:
            break
    return kept


_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "whose",
        "how",
        "does",
        "did",
        "the",
        "and",
        "for",
        "from",
        "with",
        "are",
        "was",
        "were",
        "can",
        "should",
        "must",
        "under",
        "about",
        "apply",
        "applies",
        "there",
        "this",
        "that",
        "have",
        "has",
        "into",
        "each",
        "any",
        "all",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_FLOOR_RE = re.compile(r"\b\d{1,2}\s*(?:st|nd|rd|th)?\s*floor\b", re.IGNORECASE)


def _query_tokens(query: str) -> set[str]:
    return {
        token
        for token in _WORD_RE.findall(query.casefold())
        if len(token) >= 3 and token not in _STOPWORDS
    }


def apply_lexical_prior(
    results: Sequence[RetrievalResult],
    query: str,
    *,
    max_bonus: float = 0.18,
) -> list[RetrievalResult]:
    """Nudge chunks that literally name the asked subject.

    Vector scores punish short table chunks and long acts alike; matching the
    question's own words against the title, heading path and chunk text is a
    cheap, bounded signal that the chunk is about the asked topic.
    """
    tokens = _query_tokens(query)
    if not tokens or not results:
        return list(results)

    rescored: list[RetrievalResult] = []
    for result in results:
        heading = " ".join(str(part) for part in result.metadata.get("heading_path") or ())
        labels = f"{result.metadata.get('document_title') or ''} {heading}".casefold()
        label_tokens = set(_WORD_RE.findall(labels))
        content_tokens = set(_WORD_RE.findall(result.content.casefold()))
        matched = tokens & (label_tokens | content_tokens)
        if not matched:
            rescored.append(result)
            continue
        bonus = min(
            max_bonus,
            sum(0.008 + 0.0015 * len(token) for token in matched),
        )
        # The tax chart is the canonical rate table; a rate question should see
        # it even when a generic return guide repeats more of the question words.
        if {"rate", "rates", "band", "bands"} & tokens and "tax chart" in labels:
            bonus = min(0.4, bonus + 0.22)
        # "Where" questions need a physical location; a table with a floor/office
        # column answers them better than a narrative notice.
        if "where" in query.casefold().split() and _FLOOR_RE.search(result.content):
            bonus = min(0.4, bonus + 0.22)
        rescored.append(dataclasses.replace(result, score=min(1.0, max(0.0, result.score + bonus))))
    return sorted(rescored, key=lambda result: result.score, reverse=True)


def publication_year(result: RetrievalResult) -> int | None:
    """The year of the stored publication date, falling back to the title/URL."""
    stored = result.metadata.get("published_at")
    if isinstance(stored, str) and len(stored) >= 4 and stored[:4].isdigit():
        return int(stored[:4])
    if isinstance(stored, datetime):
        return stored.year
    return document_year(result)


def prefer_fresh(
    results: Sequence[RetrievalResult],
    *,
    current_year: int,
    max_age_years: int = 5,
    fallback: bool = True,
) -> list[RetrievalResult]:
    """Drop stale documents when a current one competes for the same topic.

    A score nudge cannot beat a strong lexical match on an old Act, so for
    current-rate questions the old material is removed outright. The fallback
    keeps an answer possible when the corpus only has older material.
    """
    if not results:
        return list(results)

    cutoff = current_year - max_age_years
    fresh = [
        result for result in results if (year := publication_year(result)) is None or year >= cutoff
    ]
    if fresh or not fallback:
        return fresh
    return list(results)
