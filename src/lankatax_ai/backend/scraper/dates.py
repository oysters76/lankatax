"""Extract a document's publication date, with a provenance label.

A date is only recorded when the page or PDF states one. Scrape time is never
used as a publication date: callers fall back to ``scraped_at`` at query time
when the date is unknown.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from bs4 import BeautifulSoup as bs

__all__ = ["extract_published", "parse_date", "parse_pdf_date"]

_META_KEYS = (
    "article:published_time",
    "og:published_time",
    "datepublished",
    "date",
    "dc.date",
    "dcterms.date",
    "publish_date",
    "publish-date",
)

_DATE_ERRORS = (TypeError, ValueError)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d %B, %Y",
    "%d %b, %Y",
)

_PUBLISHED_LABEL_RE = re.compile(
    r"\b(?:published|updated|issued|date of issue|effective)\b[^0-9]{0,20}([0-9]{1,2}[./ -][A-Za-z0-9]{1,12}[./ -][0-9]{4})",
    re.IGNORECASE,
)


def _normalise(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def parse_date(value: str | None) -> datetime | None:
    """Parse an ISO, RFC 2822 or common human date; ``None`` when unknown."""
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return _normalise(datetime.fromisoformat(text))
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return _normalise(datetime.strptime(text, fmt))
        except ValueError:
            continue
    try:
        return _normalise(parsedate_to_datetime(text))
    except _DATE_ERRORS:
        return None


def _jsonld_date(soup: bs) -> tuple[datetime, str] | None:
    for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.IGNORECASE)}):
        raw = script.string or script.get_text()
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        nodes = payload if isinstance(payload, list) else [payload]
        expanded: list[object] = []
        for node in nodes:
            if isinstance(node, dict):
                expanded.append(node.get("@graph", node))
        for node in expanded:
            for item in node if isinstance(node, list) else [node]:
                if not isinstance(item, dict):
                    continue
                for key in ("datePublished", "dateModified"):
                    parsed = parse_date(item.get(key))
                    if parsed is not None:
                        return parsed, f"jsonld:{key}"
    return None


def _meta_date(soup: bs) -> tuple[datetime, str] | None:
    for key in _META_KEYS:
        for tag in soup.find_all("meta"):
            name = str(tag.get("property") or tag.get("name") or tag.get("itemprop") or "")
            if name.lower() != key:
                continue
            parsed = parse_date(str(tag.get("content") or ""))
            if parsed is not None:
                return parsed, f"meta:{key}"
    return None


def _time_date(soup: bs) -> tuple[datetime, str] | None:
    for tag in soup.find_all("time"):
        parsed = parse_date(str(tag.get("datetime") or tag.get_text(" ", strip=True)))
        if parsed is not None:
            return parsed, "time"
    return None


def _text_date(soup: bs) -> tuple[datetime, str] | None:
    text = " ".join(soup.get_text(" ", strip=True).split())
    match = _PUBLISHED_LABEL_RE.search(text[:4000])
    if not match:
        return None
    parsed = parse_date(match.group(1))
    if parsed is not None:
        return parsed, "text"
    return None


def extract_published(html: str) -> tuple[datetime | None, str | None]:
    """Return ``(published_at, source)`` for an HTML page."""
    soup = bs(html, "html.parser")
    for finder in (_jsonld_date, _meta_date, _time_date, _text_date):
        found = finder(soup)
        if found is not None:
            return found
    return None, None


_PDF_DATE_RE = re.compile(r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?")


def parse_pdf_date(value: str | None) -> datetime | None:
    """Parse the ``D:YYYYMMDDHHmmSS`` form used in PDF metadata."""
    if not value:
        return None
    match = _PDF_DATE_RE.match(value.strip())
    if match is None:
        return None
    year = int(match.group(1))
    month = int(match.group(2) or 1)
    day = int(match.group(3) or 1)
    hour = int(match.group(4) or 0)
    minute = int(match.group(5) or 0)
    second = int(match.group(6) or 0)
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError:
        return None
