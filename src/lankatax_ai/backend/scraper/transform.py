from datetime import date, datetime

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.dating import PublicationDate, infer_publication
from lankatax_ai.backend.scraper.content_hasher import compute_hash
from lankatax_ai.backend.scraper.pdf_extractor import pdf_document
from lankatax_ai.backend.scraper.types import AsyncCrawlerFetchResult


def _page_title(label: str, parsed: str) -> str:
    """Prefer the registry label when the page's <title> is a slug."""
    if not parsed:
        return label
    if not label:
        return parsed
    looks_like_slug = " " not in parsed or "_" in parsed or parsed.islower()
    return label if looks_like_slug else parsed


def _published(
    detected: datetime | None, detected_source: str | None, inferred: PublicationDate
) -> dict[str, object]:
    """Use an explicitly extracted date before the URL/title heuristic."""
    if detected is not None:
        published: date = detected.date()
        return {
            "published_at": published,
            "date_source": detected_source or "page",
            "date_precision": "day",
        }
    return {
        "published_at": inferred.on,
        "date_source": inferred.source,
        "date_precision": inferred.precision,
    }


def to_document(result: AsyncCrawlerFetchResult) -> Document | None:
    if result.is_error:
        return None

    if result.parsed_page is not None:
        inferred = infer_publication(
            url=result.url,
            title=result.parsed_page.title,
            raw_html=result.parsed_page.raw_html,
        )
        return Document(
            url=result.url,
            title=_page_title(result.entry.label, result.parsed_page.title),
            raw_text=result.parsed_page.text,
            category=result.entry.category.value,
            # The chunker reads raw_html, so an HTML-only change must still
            # mark the document for re-ingestion.
            content_hash=compute_hash(result.parsed_page.text + result.parsed_page.raw_html),
            raw_html=result.parsed_page.raw_html,
            document_kind=result.entry.kind.value,
            **_published(
                result.parsed_page.published_at,
                result.parsed_page.published_source,
                inferred,
            ),
        )

    if result.pdf_bytes is not None:
        pdf = pdf_document(result.pdf_bytes)
        inferred = infer_publication(url=result.url, title=result.entry.label)
        return Document(
            url=result.url,
            title=result.entry.label,
            raw_text=pdf.text,
            category=result.entry.category.value,
            content_hash=compute_hash(result.pdf_bytes),
            raw_html="",
            document_kind=result.entry.kind.value,
            **_published(pdf.published_at, pdf.published_source, inferred),
        )

    return None
