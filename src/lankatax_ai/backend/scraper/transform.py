from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.dating import PublicationDate, infer_publication
from lankatax_ai.backend.scraper.content_hasher import compute_hash
from lankatax_ai.backend.scraper.pdf_extractor import pdf_to_text
from lankatax_ai.backend.scraper.types import AsyncCrawlerFetchResult


def to_document(result: AsyncCrawlerFetchResult) -> Document | None:
    if result.is_error:
        return None

    if result.parsed_page is not None:
        return Document(
            url=result.url,
            title=result.parsed_page.title,
            raw_text=result.parsed_page.text,
            category=result.entry.category.value,
            # The chunker reads raw_html, so an HTML-only change must still
            # mark the document for re-ingestion.
            content_hash=compute_hash(result.parsed_page.text + result.parsed_page.raw_html),
            raw_html=result.parsed_page.raw_html,
            document_kind=result.entry.kind.value,
            **_published(
                infer_publication(
                    url=result.url,
                    title=result.parsed_page.title,
                    raw_html=result.parsed_page.raw_html,
                )
            ),
        )

    if result.pdf_bytes is not None:
        return Document(
            url=result.url,
            title=result.entry.label,
            raw_text=pdf_to_text(result.pdf_bytes),
            category=result.entry.category.value,
            content_hash=compute_hash(result.pdf_bytes),
            raw_html="",
            document_kind=result.entry.kind.value,
            **_published(infer_publication(url=result.url, title=result.entry.label)),
        )

    return None


def _published(found: PublicationDate) -> dict[str, object]:
    """Map a date guess onto the document columns."""
    return {
        "published_at": found.on,
        "date_source": found.source,
        "date_precision": found.precision,
    }
