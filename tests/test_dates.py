from __future__ import annotations

from datetime import UTC, datetime

import pytest

from lankatax_ai.backend.scraper.dates import extract_published, parse_date, parse_pdf_date

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-04-01", datetime(2025, 4, 1, tzinfo=UTC)),
        ("2025-04-01T10:30:00Z", datetime(2025, 4, 1, 10, 30, tzinfo=UTC)),
        ("01 April 2025", datetime(2025, 4, 1, tzinfo=UTC)),
        ("1 Apr 2025", datetime(2025, 4, 1, tzinfo=UTC)),
        ("April 1, 2025", datetime(2025, 4, 1, tzinfo=UTC)),
        ("01/04/2025", datetime(2025, 4, 1, tzinfo=UTC)),
    ],
)
def test_parse_date_formats(value, expected):
    assert parse_date(value) == expected


def test_parse_date_rejects_unknown_values():
    assert parse_date("soon") is None
    assert parse_date("") is None


def test_meta_tag_wins_with_provenance():
    published, source = extract_published(
        '<html><head><meta property="article:published_time" '
        'content="2025-04-01T08:00:00+05:30"></head><body></body></html>'
    )

    assert published == datetime(2025, 4, 1, 2, 30, tzinfo=UTC)
    assert source == "meta:article:published_time"


def test_jsonld_date_is_read():
    html = """
    <html><head><script type="application/ld+json">
    {"@type": "Article", "datePublished": "2024-12-31"}
    </script></head><body></body></html>
    """

    published, source = extract_published(html)

    assert published == datetime(2024, 12, 31, tzinfo=UTC)
    assert source == "jsonld:datePublished"


def test_time_element_is_read():
    html = '<html><body><time datetime="2023-06-15">June 2023</time></body></html>'

    published, source = extract_published(html)

    assert published == datetime(2023, 6, 15, tzinfo=UTC)
    assert source == "time"


def test_visible_published_label_is_read():
    html = "<html><body><p>Published: 15 June 2023</p></body></html>"

    published, source = extract_published(html)

    assert published == datetime(2023, 6, 15, tzinfo=UTC)
    assert source == "text"


def test_unknown_page_has_no_date():
    assert extract_published("<html><body><p>No date here.</p></body></html>") == (None, None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("D:20240401103000", datetime(2024, 4, 1, 10, 30, tzinfo=UTC)),
        ("D:20240401", datetime(2024, 4, 1, tzinfo=UTC)),
        ("D:2024", datetime(2024, 1, 1, tzinfo=UTC)),
    ],
)
def test_parse_pdf_date(value, expected):
    assert parse_pdf_date(value) == expected


def test_parse_pdf_date_rejects_invalid():
    assert parse_pdf_date(None) is None
    assert parse_pdf_date("not-a-date") is None
