import io
from dataclasses import dataclass
from datetime import datetime

import pdfplumber

from lankatax_ai.backend.documents.page_marker import (
    PAGE_MARKER,
    PAGE_MARKER_PATTERN,
    format_page_marker,
)
from lankatax_ai.backend.scraper.dates import parse_pdf_date

__all__ = [
    "PAGE_MARKER",
    "PAGE_MARKER_PATTERN",
    "PDFContent",
    "format_page_marker",
    "pdf_document",
    "pdf_to_text",
    "safe_str",
]


def safe_str(s: str | None) -> str:
    return "" if s is None else s


@dataclass(frozen=True, slots=True)
class PDFContent:
    text: str
    published_at: datetime | None = None
    published_source: str | None = None


def pdf_document(pdf_bytes: bytes) -> PDFContent:
    """Extract page-marked text and the closest available publication date."""
    text: str = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            page_text = format_page_marker(i)
            page_text += safe_str(page.extract_text())
            text += page_text
        metadata = pdf.metadata or {}
    published_at: datetime | None = None
    published_source: str | None = None
    for key in ("CreationDate", "ModDate"):
        published_at = parse_pdf_date(str(metadata.get(key) or ""))
        if published_at is not None:
            published_source = f"pdf:{key.lower()}"
            break
    return PDFContent(text=text, published_at=published_at, published_source=published_source)


def pdf_to_text(pdf_bytes: bytes) -> str:
    return pdf_document(pdf_bytes).text
