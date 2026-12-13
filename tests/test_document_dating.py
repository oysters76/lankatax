"""Publication-date inference tests."""

from __future__ import annotations

from datetime import date

import pytest

from lankatax_ai.backend.documents.dating import infer_publication

pytestmark = pytest.mark.unit


def test_page_metadata_wins_over_the_url() -> None:
    found = infer_publication(
        url="https://www.ird.gov.lk/en/SitePages/Value%20Added%20Tax%20(VAT).aspx?menuid=1204",
        title="Value Added Tax (VAT)",
        raw_html='<meta property="article:published_time" content="2026-06-03T00:00:00Z">',
    )

    assert found.on == date(2026, 6, 3)
    assert (found.source, found.precision) == ("page-metadata", "day")


def test_a_year_range_takes_the_current_edition() -> None:
    found = infer_publication(url="https://www.ird.gov.lk/tax_chart_2526.aspx", title="Tax Chart")

    assert found.on == date(2026, 1, 1)
    assert (found.source, found.precision) == ("url", "year")


def test_a_year_month_in_a_file_name_is_kept() -> None:
    found = infer_publication(
        url="https://www.ird.gov.lk/Attachments/820/Sec_TRC_19012026_E.pdf",
        title="SEC_PN_IT_2026-06_E",
    )

    assert found.on == date(2026, 6, 1)
    assert found.precision == "month"


def test_a_year_in_a_file_name_is_kept() -> None:
    found = infer_publication(
        url="https://www.ird.gov.lk/Income%20Tax_2017/IR_Act_No_24_2017_E.pdf",
        title="IR Act No. 24 of 2017",
    )

    assert found.on == date(2017, 1, 1)
    assert found.precision == "year"


def test_a_menu_id_is_not_read_as_a_year() -> None:
    found = infer_publication(
        url="https://www.ird.gov.lk/en/SitePages/FAQs.aspx", title="Frequently asked questions"
    )

    assert found.on is None
    assert found.source is None


def test_an_unreadable_metadata_date_falls_through() -> None:
    found = infer_publication(
        url="https://www.ird.gov.lk/en/Publications/Guide.aspx?menuid=1403",
        title="Guide to Taxpayers",
        raw_html='<meta name="date" content="2026-13-45">',
    )

    assert found.on is None
