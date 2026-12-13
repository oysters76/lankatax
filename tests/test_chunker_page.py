from __future__ import annotations

import pytest

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.page_marker import format_page_marker
from lankatax_ai.backend.ingestion.chunker import chunk_document
from lankatax_ai.backend.ingestion.types import ChunkConfig

pytestmark = pytest.mark.unit


def _page(raw_html: str, title: str = "Tax Chart 2025/2026") -> Document:
    return Document(
        url="https://www.ird.gov.lk/tax_chart",
        title=title,
        raw_text="",
        raw_html=raw_html,
        category="publication",
        content_hash="x",
        document_kind="page",
    )


def test_a_table_row_keeps_its_label_and_value_together():
    html = """
    <div>
      <h2>Tax Rates for Companies</h2>
      <table>
        <tr><th colspan="2">Standard Rate</th></tr>
        <tr><td>Taxable income of a company</td><td>30%</td></tr>
      </table>
      <h2>Reliefs</h2>
      <p>Personal relief is Rs. 1,800,000.</p>
    </div>
    """

    chunks = chunk_document(_page(html), ChunkConfig())
    text = "\n".join(chunk.content for chunk in chunks)

    assert "Taxable income of a company | 30%" in text
    assert "Tax Chart 2025/2026 > Tax Rates for Companies" in text


def test_two_sections_never_share_a_chunk():
    html = """
    <h2>Corporate tax rates</h2>
    <p>The standard rate is 30%.</p>
    <h2>Penalties</h2>
    <p>Late payment attracts a penalty.</p>
    """

    chunks = chunk_document(_page(html), ChunkConfig())

    assert len(chunks) == 2
    assert "Corporate tax rates" in chunks[0].content
    assert "30%" in chunks[0].content
    assert "Late payment" not in chunks[0].content
    assert "Penalties" in chunks[1].content


def test_numbered_section_is_a_heading():
    html = """
    <p>7. Capital gains</p>
    <p>A capital gain is the profit from realizing an investment asset.</p>
    <p>8. Exemptions</p>
    <p>Small gains are exempt.</p>
    """

    chunks = chunk_document(_page(html, title="Inland Revenue Act"), ChunkConfig())

    assert len(chunks) == 2
    assert chunks[0].citation.heading_path == ["7. Capital gains"]
    assert "Inland Revenue Act > 7. Capital gains" in chunks[0].content
    assert chunks[1].citation.heading_path == ["8. Exemptions"]


def test_numbered_paragraph_is_not_a_heading():
    html = """
    <h2>Application</h2>
    <p>7. The following provisions apply to every registered person.</p>
    """

    chunks = chunk_document(_page(html), ChunkConfig())

    assert len(chunks) == 1
    assert chunks[0].citation.heading_path == ["Application"]
    assert "7. The following provisions" in chunks[0].content


def test_heading_stack_resets():
    html = """
    <h1>Part One</h1>
    <h2>First section</h2>
    <p>Alpha text.</p>
    <h1>Part Two</h1>
    <p>Beta text.</p>
    """

    chunks = chunk_document(_page(html), ChunkConfig())

    assert chunks[0].citation.heading_path == ["Part One", "First section"]
    assert chunks[1].citation.heading_path == ["Part Two"]


def test_oversized_table_repeats_header_and_never_splits_a_row():
    rows = "".join(f"<tr><td>row {i}</td><td>{'x' * 40}</td></tr>" for i in range(30))
    html = f"<h2>Rates</h2><table><tr><th>Item</th><th>Rate</th></tr>{rows}</table>"

    chunks = chunk_document(_page(html), ChunkConfig(max_tokens=60, overlap_tokens=5))
    table_chunks = [c for c in chunks if c.citation.boundary == "table"]

    assert len(table_chunks) > 1
    for chunk in table_chunks:
        assert "Item | Rate" in chunk.content
        assert "Rates" in chunk.content
        for line in chunk.content.splitlines():
            if "row" in line:
                assert line.count("|") == 1


def test_pdf_page_range_is_preserved():
    doc = Document(
        url="https://www.ird.gov.lk/guide.pdf",
        title="Guide",
        raw_text=(
            f"{format_page_marker(1)}Short page one text.\n"
            f"{format_page_marker(2)}Short page two text."
        ),
        raw_html="",
        category="guide",
        content_hash="x",
        document_kind="pdf",
    )

    chunks = chunk_document(doc, ChunkConfig())

    assert chunks
    assert chunks[0].citation.page_start == 1
    assert chunks[-1].citation.page_end == 2
