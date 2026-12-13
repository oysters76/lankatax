from __future__ import annotations

from datetime import date

import pytest

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.page_marker import format_page_marker
from lankatax_ai.backend.ingestion.chunker.common import (
    extract_pages_and_clean,
    merge_blocks_to_chunks,
)
from lankatax_ai.backend.ingestion.chunker.structural import chunk_structural
from lankatax_ai.backend.ingestion.types import BlockType, ChunkConfig, RawBlock

pytestmark = pytest.mark.unit


def test_chunk_starting_with_overlap_keeps_the_previous_page():
    blocks = [
        RawBlock(
            block_type=BlockType.paragraph,
            content=format_page_marker(1) + " ".join(["alpha"] * 60),
        ),
        RawBlock(
            block_type=BlockType.paragraph,
            content=format_page_marker(2) + " ".join(["beta"] * 60),
        ),
    ]

    chunks = merge_blocks_to_chunks([blocks], ChunkConfig(max_tokens=80, overlap_tokens=10))

    assert len(chunks) == 2
    page_start, page_end, _ = extract_pages_and_clean(chunks[1])
    assert (page_start, page_end) == (1, 2)


def _page(raw_html: str) -> Document:
    return Document(
        url="https://www.ird.gov.lk/tax_chart",
        title="Tax Chart 2025/2026",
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

    chunks = chunk_structural(_page(html), ChunkConfig())
    text = "\n".join(chunk.content for chunk in chunks)

    assert "Taxable income of a company | 30%" in text
    assert "Standard Rate" in text
    assert "Companies" in text


def test_chunk_metadata_carries_the_publication_date():
    page = _page("<div><h2>Title</h2><p>Body text for the chunk.</p></div>")
    page.published_at = date(2026, 6, 3)
    page.date_precision = "day"

    chunk = chunk_structural(page, ChunkConfig())[0]

    assert chunk.citation.published_at == "2026-06-03"
    assert chunk.citation.date_precision == "day"


def test_page_text_is_not_lost_when_the_markup_has_no_blocks_for_it():
    # IRD rows are sometimes bare text with <br>, which the block parser skips.
    raw_html = "<div><p>Introduction only.</p>Affidavit<br>50/-<br>Notary<br>2,000/-</div>"
    page = _page(raw_html)
    page.raw_text = "Introduction only.\nAffidavit\n50/-\nNotary\n2,000/-"

    chunks = chunk_structural(page, ChunkConfig())
    text = "\n".join(chunk.content for chunk in chunks)

    assert "Affidavit" in text
    assert "2,000/-" in text


def test_a_rate_table_becomes_its_own_chunk():
    # Merged into a 2k-character chunk the table's embedding stops matching a
    # question about one row; the corporate rate table needs its own chunk.
    html = """
    <div>
      <h2>Tax Rates for Individuals</h2>
      <p>First Rs. 1,000,000 is taxed at 6%.</p>
      <h2>Tax Rates for Companies</h2>
      <table>
        <tr><th>Description</th><th>Rate</th></tr>
        <tr><td>Standard Rate: Taxable income of a company</td><td>30%</td></tr>
        <tr><td>Gains from a service rendered outside Sri Lanka</td><td>14%</td></tr>
      </table>
      <h2>Reliefs</h2>
      <p>Personal relief is Rs. 1,800,000.</p>
    </div>
    """

    chunks = chunk_structural(_page(html), ChunkConfig(max_tokens=40))

    table_chunks = [c.content for c in chunks if "Taxable income of a company" in c.content]
    assert len(table_chunks) == 1
    assert "30%" in table_chunks[0]
    assert "Personal relief" not in table_chunks[0]
