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

from lankatax_ai.backend.rag.types import RetrievalResult

__all__ = [
    "SourcePrior",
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
        year = publication_year(result)
        if year is not None:
            if year >= self.current_year - 1:
                bonus += self.recent_bonus
            elif year <= self.stale_before:
                bonus -= self.stale_penalty
        return bonus


def publication_year(result: RetrievalResult) -> int | None:
    """The year of the stored publication date, falling back to the title/URL."""
    stored = result.metadata.get("published_at")
    if isinstance(stored, str) and len(stored) >= 4 and stored[:4].isdigit():
        return int(stored[:4])
    return document_year(result)


def document_year(result: RetrievalResult) -> int | None:
    """The most recent four-digit year in the document title or URL, if any."""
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


def prefer_fresh(
    results: Sequence[RetrievalResult],
    *,
    current_year: int,
    max_age_years: int = 5,
    fallback: bool = True,
) -> list[RetrievalResult]:
    """Keep current documents, unless nothing current competes with them.

    A score nudge cannot beat a strong lexical match on an old Act, so for
    current-rate questions the old material is removed outright. The fallback
    matters: when the corpus only has older material for a topic, dropping it
    would turn a correct answer into a refusal.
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
