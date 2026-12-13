"""Infer when an IRD document was published.

The corpus carries superseded material next to current pages, so ranking needs a
document's vintage. IRD publishes no reliable date on every page, and a wrong
date is worse than none: this module only reports dates it can read from
metadata, a year-month in the URL or file name, or the year in the title, and
says which of those it used.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import date

__all__ = ["PublicationDate", "infer_publication"]

_META_RE = re.compile(
    r"""<meta[^>]+(?:property|name)=["'](?:article:published_time|date|published|"""
    r"""publishdate|publish_date|ows_PublishedDate)["'][^>]+content=["']"""
    r"""((?:19|20)\d{2})-(\d{2})-(\d{2})""",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[-/]\s*((?:19|20)\d{2})(?!\d)")
# IRD writes the edition without the century: "tax_chart_2526" is 2025/2026.
_SHORT_RANGE_RE = re.compile(r"(?<!\d)(2[0-9])(2[0-9])(?!\d)")
_YEAR_MONTH_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_/. ](0[1-9]|1[0-2])(?!\d)")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


@dataclasses.dataclass(frozen=True, slots=True)
class PublicationDate:
    """A publication date plus where it came from and how exact it is."""

    on: date | None = None
    source: str | None = None
    precision: str | None = None


def infer_publication(*, url: str, title: str, raw_html: str | None = None) -> PublicationDate:
    """Best available publication date for one document, or an empty guess."""
    if raw_html:
        meta = _META_RE.search(raw_html)
        if meta is not None:
            year, month, day = (int(part) for part in meta.groups())
            try:
                return PublicationDate(date(year, month, day), "page-metadata", "day")
            except ValueError:
                pass

    for text, source in ((url, "url"), (title, "title")):
        found = _from_text(text, source)
        if found is not None:
            return found

    return PublicationDate()


def _from_text(text: str, source: str) -> PublicationDate | None:
    if not text:
        return None

    # A year range ("Tax Chart 2025/2026", "Asmt_IIT_004_2023_2024") describes
    # the edition's validity window, so the later year is the current one.
    year_range = _RANGE_RE.search(text)
    if year_range is not None:
        year = max(int(year_range.group(1)), int(year_range.group(2)))
        return PublicationDate(date(year, 1, 1), source, "year")

    for match in _SHORT_RANGE_RE.finditer(text):
        first, second = int(match.group(1)), int(match.group(2))
        if second == first + 1:
            return PublicationDate(date(2000 + second, 1, 1), source, "year")

    year_month = _YEAR_MONTH_RE.search(text)
    if year_month is not None:
        return PublicationDate(
            date(int(year_month.group(1)), int(year_month.group(2)), 1), source, "month"
        )

    year_only = _YEAR_RE.search(text)
    if year_only is not None:
        return PublicationDate(date(int(year_only.group(1)), 1, 1), source, "year")

    return None
