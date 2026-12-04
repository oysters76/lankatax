from __future__ import annotations

from uuid import uuid4

import pytest

from lankatax_ai.backend.rag.evidence import Evidence, format_block
from lankatax_ai.backend.rag.types import RetrievalResult

pytestmark = pytest.mark.unit


def _result(content: str = "PAYE text", **metadata) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content=content,
        score=0.8,
        vector_score=0.8,
        keyword_score=None,
        metadata=metadata
        or {
            "document_title": "PAYE guide",
            "from_url": "https://ird.gov.lk/paye",
            "document_kind": "page",
        },
    )


def test_blocks_are_numbered_in_list_order():
    evidence = Evidence((_result("first"), _result("second")))

    assert evidence.text == (
        "[1] [Source: PAYE guide, https://ird.gov.lk/paye]\nfirst\n\n"
        "[2] [Source: PAYE guide, https://ird.gov.lk/paye]\nsecond"
    )


def test_pdf_blocks_show_the_page_range():
    result = _result(
        document_title="Circular",
        document_kind="pdf",
        page_start=4,
        page_end=5,
        from_url="https://ird.gov.lk/c.pdf",
    )

    assert format_block(3, result).startswith(
        "[3] [Source: Circular, p.4-5, https://ird.gov.lk/c.pdf]\n"
    )


def test_markers_resolve_to_the_same_chunks():
    first = _result("first")
    second = _result("second")
    evidence = Evidence((first, second))

    assert evidence.chunk(1) is first
    assert evidence.chunk(2) is second
    assert evidence.chunk(0) is None
    assert evidence.chunk(3) is None


def test_empty_evidence_is_falsey():
    assert not Evidence()
    assert Evidence().best_score == 0.0
