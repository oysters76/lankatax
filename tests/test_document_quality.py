"""Tests for the extracted-text quality gate."""

from __future__ import annotations

import pytest

from lankatax_ai.backend.documents.quality import assess_extracted_text

pytestmark = pytest.mark.unit

CLEAN = (
    "The standard rate of value added tax is eighteen per centum with effect from "
    "the first day of January 2024. Registration is required where taxable supplies "
    "exceed fifteen million rupees for a quarter."
)


def test_clean_text_is_usable() -> None:
    assert assess_extracted_text(CLEAN).usable


def test_a_near_empty_document_needs_ocr() -> None:
    verdict = assess_extracted_text("2009_1599_13(E)")

    assert not verdict.usable
    assert verdict.reason == "too-short"


def test_glyph_identifiers_need_ocr() -> None:
    text = CLEAN + " " + " ".join(["(cid:242)", "(cid:226)", "(cid:229)"] * 10)

    verdict = assess_extracted_text(text)

    assert not verdict.usable
    assert verdict.reason == "glyph-noise"


def test_private_use_characters_means_a_legacy_font() -> None:
    text = CLEAN + " " + "".join(chr(0xE000 + index) for index in range(40))

    verdict = assess_extracted_text(text)

    assert not verdict.usable
    assert verdict.reason == "legacy-font"


def test_a_missing_text_is_unusable() -> None:
    assert not assess_extracted_text(None).usable
    assert not assess_extracted_text("   ").usable


def test_a_few_control_characters_are_tolerated() -> None:
    text = CLEAN + "\x0c"  # a form feed from PDF extraction

    assert assess_extracted_text(text).usable


def test_a_non_english_document_is_withheld() -> None:
    text = "ශ්‍රී ලංකා දේශීය ආදායම් බදු චක්‍ර අංක. 5 " * 20

    verdict = assess_extracted_text(text)

    assert not verdict.usable
    assert verdict.reason == "non-english"
