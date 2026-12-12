"""Citation snippets: no mid-word cuts, sentence endings, question focus."""

from __future__ import annotations

import pytest

from lankatax_ai.backend.services.ask.snippet import make_snippet

pytestmark = pytest.mark.unit


def test_short_text_is_returned_unchanged() -> None:
    result = make_snippet("A short passage.")

    assert result.text == "A short passage."
    assert result.truncated is False


def test_normalises_whitespace_and_edges() -> None:
    result = make_snippet("  one\n\n two\tthree  ")

    assert result.text == "one two three"
    assert result.truncated is False


def test_empty_content_is_empty() -> None:
    result = make_snippet("  \n ")

    assert result.text == ""
    assert result.truncated is False


def test_cuts_at_a_word_boundary() -> None:
    result = make_snippet("alpha " * 80, limit=50)

    assert result.truncated is True
    assert result.text.endswith("alpha")
    assert "  " not in result.text


def test_prefers_a_sentence_end_past_half_the_limit() -> None:
    text = "The first rule is simple. The second rule covers residents only."

    result = make_snippet(text, limit=30)

    assert result.text == "The first rule is simple."


def test_does_not_treat_an_abbreviation_as_a_sentence_end() -> None:
    text = "Tax rates rise. Rs. 1,800,000 is the relief for residents."

    result = make_snippet(text, limit=22)

    assert result.text == "Tax rates rise."


def test_hard_cuts_text_without_spaces() -> None:
    result = make_snippet("க" * 300, limit=50)

    assert len(result.text) == 50
    assert result.truncated is True


def test_exact_limit_is_not_truncated() -> None:
    result = make_snippet("x" * 40, limit=40)

    assert result.text == "x" * 40
    assert result.truncated is False


def test_focus_selects_the_matching_sentence() -> None:
    text = (
        "VAT applies to goods. PAYE applies to employment income. "
        "TIN registration is required before filing."
    )

    result = make_snippet(text, limit=80, focus="When is TIN registration required?")

    assert "TIN registration" in result.text
    assert result.truncated is True


def test_unmatched_focus_falls_back_to_the_head() -> None:
    text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."

    result = make_snippet(text, limit=22, focus="completely unrelated words")

    assert result.text.startswith("Alpha")


def test_focused_excerpt_respects_the_limit() -> None:
    text = "Alpha beta gamma delta epsilon. " * 20 + "TIN registration is required."

    result = make_snippet(text, limit=60, focus="TIN registration required")

    assert len(result.text) <= 60
    assert result.truncated is True


def test_keeps_a_figure_that_starts_at_the_cut() -> None:
    text = "Personal relief for residents is Rs. 1,800,000/- and is not available for gains."

    result = make_snippet(text, limit=40)

    assert result.text == "Personal relief for residents is Rs. 1,800,000/-"
    assert result.truncated is True


def test_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError):
        make_snippet("text", limit=0)
