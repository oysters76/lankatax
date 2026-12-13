"""Tests for the recency/authority prior used when ranking retrieved chunks."""

from __future__ import annotations

from uuid import uuid4

import pytest

from lankatax_ai.backend.rag.ranking import (
    SourcePrior,
    apply_source_prior,
    diversify,
    document_year,
    prefer_fresh,
    publication_year,
    trim_weak,
)
from lankatax_ai.backend.rag.types import RetrievalResult

pytestmark = pytest.mark.unit

PRIOR = SourcePrior(current_year=2026)


def _result(
    *,
    title: str = "document",
    url: str = "https://www.ird.gov.lk/document.pdf",
    kind: str = "pdf",
    score: float = 0.5,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="text",
        score=score,
        vector_score=score,
        keyword_score=None,
        metadata={"document_title": title, "from_url": url, "document_kind": kind},
    )


def test_a_page_gets_the_page_bonus() -> None:
    page = _result(title="Value Added Tax (VAT)", url="https://ird.gov.lk/vat", kind="page")

    assert PRIOR.adjustment(page) == pytest.approx(PRIOR.page_bonus)


def test_a_recent_document_gets_the_recency_bonus() -> None:
    assert PRIOR.adjustment(_result(title="VAT 2026 notice")) == pytest.approx(PRIOR.recent_bonus)
    assert PRIOR.adjustment(_result(title="Tax Chart 2025/2026")) == pytest.approx(
        PRIOR.recent_bonus
    )


def test_an_old_document_is_penalised() -> None:
    assert PRIOR.adjustment(_result(title="IR Act No. 24 of 2017")) == pytest.approx(
        -PRIOR.stale_penalty
    )
    assert PRIOR.adjustment(_result(title="Gazette 2006")) == pytest.approx(-PRIOR.stale_penalty)


def test_a_document_without_a_year_is_neutral() -> None:
    assert PRIOR.adjustment(_result(title="Undated circular")) == 0.0


def test_years_are_read_from_the_url_when_the_title_has_none() -> None:
    result = _result(title="SSCL Act", url="https://ird.gov.lk/SSCL_2026_Changes.pdf")

    assert document_year(result) == 2026
    assert PRIOR.adjustment(result) == pytest.approx(PRIOR.recent_bonus)


def test_the_most_recent_year_wins() -> None:
    result = _result(title="Consolidation 2015 of Act No. 10 of 2006")

    assert document_year(result) == 2015


def test_a_current_page_overtakes_a_near_tie_from_an_old_gazette() -> None:
    gazette = _result(title="Stamp Duty Gazette 2006", score=0.50)
    page = _result(kind="page", title="Stamp Duty", url="https://ird.gov.lk/stampduty", score=0.48)

    ranked = apply_source_prior([gazette, page], PRIOR)

    assert [result.metadata["document_title"] for result in ranked] == [
        "Stamp Duty",
        "Stamp Duty Gazette 2006",
    ]


def test_relevance_still_wins_when_the_gap_is_wide() -> None:
    gazette = _result(title="Gazette 2006", score=0.90)
    page = _result(kind="page", title="Stamp Duty", score=0.30)

    ranked = apply_source_prior([page, gazette], PRIOR)

    assert ranked[0].metadata["document_title"] == "Gazette 2006"


def test_scores_stay_within_zero_and_one() -> None:
    ranked = apply_source_prior(
        [
            _result(kind="page", title="VAT 2026", score=0.99),
            _result(title="Gazette 2006", score=0.01),
        ],
        PRIOR,
    )

    assert ranked[0].score == 1.0
    assert ranked[1].score == 0.0


def test_the_original_result_is_not_mutated() -> None:
    result = _result(kind="page", title="VAT", score=0.5)

    apply_source_prior([result], PRIOR)

    assert result.score == 0.5


def test_diversify_caps_chunks_per_document():
    document = uuid4()
    results = [
        RetrievalResult(
            chunk_id=uuid4(),
            document_id=document,
            content="text",
            score=0.5 - index / 100,
            vector_score=None,
            keyword_score=None,
            metadata={"document_title": "one document"},
        )
        for index in range(5)
    ]

    kept = diversify(results, max_per_document=2, top_k=5)

    assert len(kept) == 2
    assert {result.document_id for result in kept} == {document}


def test_diversify_keeps_the_best_chunks_of_each_document():
    first, second = uuid4(), uuid4()
    results = [
        RetrievalResult(uuid4(), first, "a", 0.9, None, None, {}),
        RetrievalResult(uuid4(), first, "b", 0.8, None, None, {}),
        RetrievalResult(uuid4(), first, "c", 0.7, None, None, {}),
        RetrievalResult(uuid4(), second, "d", 0.6, None, None, {}),
    ]

    kept = diversify(results, max_per_document=2, top_k=4)

    assert [result.content for result in kept] == ["a", "b", "d"]


def test_diversify_is_a_no_op_when_disabled():
    results = [RetrievalResult(uuid4(), uuid4(), "a", 0.5, None, None, {})]

    assert diversify(results, max_per_document=0) == results


def test_trim_weak_drops_the_tail_below_the_relative_floor():
    strong = RetrievalResult(uuid4(), uuid4(), "strong", 0.50, None, None, {})
    weak = RetrievalResult(uuid4(), uuid4(), "weak", 0.20, None, None, {})

    assert trim_weak([strong, weak], floor_ratio=0.6) == [strong]


def test_trim_weak_keeps_everything_when_results_are_close():
    first = RetrievalResult(uuid4(), uuid4(), "a", 0.50, None, None, {})
    second = RetrievalResult(uuid4(), uuid4(), "b", 0.45, None, None, {})

    assert trim_weak([first, second], floor_ratio=0.6) == [first, second]


def test_trim_weak_is_a_no_op_when_disabled():
    weak = RetrievalResult(uuid4(), uuid4(), "weak", 0.1, None, None, {})

    assert trim_weak([weak], floor_ratio=0.0) == [weak]


def test_a_stored_publication_date_beats_a_year_in_the_url():
    result = RetrievalResult(
        uuid4(),
        uuid4(),
        "text",
        0.5,
        None,
        None,
        {
            "document_title": "VAT page",
            "from_url": "https://ird.gov.lk/vat.aspx?menuid=1204",
            "published_at": "2026-06-03",
            "date_precision": "day",
        },
    )

    assert publication_year(result) == 2026
    assert PRIOR.adjustment(result) == pytest.approx(PRIOR.recent_bonus)


def test_a_stored_old_date_is_penalised_even_without_a_year_in_the_url():
    result = RetrievalResult(
        uuid4(),
        uuid4(),
        "text",
        0.5,
        None,
        None,
        {
            "document_title": "Notice",
            "from_url": "https://ird.gov.lk/n1.pdf",
            "published_at": "2012-03-01",
        },
    )

    assert PRIOR.adjustment(result) == pytest.approx(-PRIOR.stale_penalty)


def test_a_document_without_a_stored_date_still_uses_the_title_year():
    result = RetrievalResult(
        uuid4(), uuid4(), "text", 0.5, None, None, {"document_title": "Gazette 2006"}
    )

    assert publication_year(result) == 2006


def test_prefer_fresh_drops_superseded_documents():
    old = _result(title="Gazette 2006", score=0.9)
    current = _result(title="Tax Chart 2026", kind="page", score=0.5)

    assert prefer_fresh([old, current], current_year=2026) == [current]


def test_prefer_fresh_keeps_old_documents_when_nothing_current_competes():
    only_old = [_result(title="IR Act No. 24 of 2017", score=0.6)]

    assert prefer_fresh(only_old, current_year=2026) == only_old


def test_prefer_fresh_keeps_undated_documents():
    undated = _result(title="Undated circular", score=0.5)

    assert prefer_fresh([undated], current_year=2026) == [undated]


def test_prefer_fresh_can_be_strict():
    old = _result(title="Gazette 2006", score=0.9)

    assert prefer_fresh([old], current_year=2026, fallback=False) == []
