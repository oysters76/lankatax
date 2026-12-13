from datetime import UTC, date, datetime
from unittest.mock import patch

from lankatax_ai.backend.scraper.content_hasher import compute_hash
from lankatax_ai.backend.scraper.pdf_extractor import PDFContent
from lankatax_ai.backend.scraper.transform import to_document
from lankatax_ai.backend.scraper.types import (
    AsyncCrawlerErrorKind,
    AsyncCrawlerFetchResult,
    AsyncCrawlerParsedPage,
)
from lankatax_ai.backend.types import DocumentKind
from tests.helpers import make_scrapable_url_entry as _make_entry


def test_error_result_returns_none():
    """Crawl errors (404, timeout, etc.) should produce no document record."""
    result = AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/missing",
        entry=_make_entry(),
        error=AsyncCrawlerErrorKind.not_found,
    )
    assert to_document(result) is None


def test_no_page_no_pdf_returns_none():
    """A result with neither parsed page nor PDF bytes should return None."""
    result = AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/empty",
        entry=_make_entry(),
    )
    assert to_document(result) is None


def test_page_result_converts():
    """HTML page result should map to a DocumentRecord with correct fields and hash."""
    page = AsyncCrawlerParsedPage(
        title="Income Tax",
        text="Income tax is charged on all persons.",
        raw_html="<div>Income tax is charged on all persons.</div>",
        pdf_links=[],
    )
    result = AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/income-tax",
        entry=_make_entry(),
        parsed_page=page,
    )
    record = to_document(result)

    assert record is not None
    assert record.url == "https://www.ird.gov.lk/income-tax"
    assert record.title == "Income Tax"
    assert record.raw_text == "Income tax is charged on all persons."
    assert record.category == "tax_info"
    assert record.content_hash == compute_hash(
        "Income tax is charged on all persons." + "<div>Income tax is charged on all persons.</div>"
    )
    assert record.raw_html != ""
    assert record.document_kind == "page"


@patch(
    "lankatax_ai.backend.scraper.transform.pdf_document",
    return_value=PDFContent(
        text="Extracted PDF text",
        published_at=datetime(2024, 1, 2, tzinfo=UTC),
        published_source="pdf:creationdate",
    ),
)
def test_pdf_result_converts(mock_pdf):
    """PDF result should use entry label as title and hash the raw bytes."""
    pdf_bytes = b"%PDF-fake-content"
    result = AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/guide.pdf",
        entry=_make_entry(kind=DocumentKind.pdf, label="Tax Guide"),
        pdf_bytes=pdf_bytes,
    )
    record = to_document(result)

    assert record is not None
    assert record.url == "https://www.ird.gov.lk/guide.pdf"
    assert record.title == "Tax Guide"
    assert record.raw_text == "Extracted PDF text"
    assert record.content_hash == compute_hash(pdf_bytes)
    assert record.raw_html == ""
    assert record.document_kind == "pdf"
    assert record.published_at == date(2024, 1, 2)
    assert record.date_source == "pdf:creationdate"
    assert record.date_precision == "day"
    mock_pdf.assert_called_once_with(pdf_bytes)


def test_page_result_keeps_publication_metadata():
    page = AsyncCrawlerParsedPage(
        title="Tax Chart",
        text="Rates",
        raw_html="<p>Rates</p>",
        pdf_links=[],
        published_at=datetime(2025, 4, 1, tzinfo=UTC),
        published_source="meta:date",
    )
    record = to_document(
        AsyncCrawlerFetchResult(
            url="https://www.ird.gov.lk/chart",
            entry=_make_entry(),
            parsed_page=page,
        )
    )

    assert record is not None
    assert record.published_at == date(2025, 4, 1)
    assert record.date_source == "meta:date"
    assert record.date_precision == "day"


def test_page_takes_priority_over_pdf():
    """When both parsed_page and pdf_bytes exist, the page should be used."""
    page = AsyncCrawlerParsedPage(
        title="Page Title",
        text="Page content",
        raw_html="<p>Page content</p>",
        pdf_links=[],
    )
    result = AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/both",
        entry=_make_entry(),
        parsed_page=page,
        pdf_bytes=b"%PDF-also-here",
    )
    record = to_document(result)

    assert record is not None
    assert record.title == "Page Title"
    assert record.raw_text == "Page content"


def _page_result(raw_html: str):
    return AsyncCrawlerFetchResult(
        url="https://www.ird.gov.lk/tax-chart",
        entry=_make_entry(),
        parsed_page=AsyncCrawlerParsedPage(
            title="Tax Chart",
            text="Tax Rates for Companies",
            raw_html=raw_html,
            pdf_links=[],
        ),
    )


def test_an_html_only_change_changes_the_page_hash():
    """The chunker parses raw_html, so its changes must invalidate the hash."""
    plain = to_document(_page_result("<p>30%</p>"))
    table = to_document(_page_result("<table><tr><td>30%</td></tr></table>"))

    assert plain is not None and table is not None
    assert plain.content_hash != table.content_hash
