"""Decide whether a PDF's extracted text is usable before it reaches the index.

Legacy IRD PDFs (Sinhala/Tamil fonts, scanned tables, old gazettes) frequently
extract as glyph identifiers rather than readable text: ``(cid:242)`` tokens,
private-use characters, or almost nothing at all. HTML pages are parsed
structurally and never need this check, so it applies to PDFs only. Such a
document cannot answer a question, but its chunks still compete for retrieval
slots and pollute context precision. Those documents are quarantined: no chunks,
never retrieved, reason recorded. Recovering them needs OCR, which is out of
scope here.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata

__all__ = ["TextQuality", "assess_extracted_text"]

_CID_RE = re.compile(r"\(cid:\d+\)")
_MIN_TEXT_CHARS = 200
_MAX_CID_TOKENS = 2
_MAX_PRIVATE_USE_RATIO = 0.02
_MIN_LATIN_LETTER_RATIO = 0.5


@dataclasses.dataclass(frozen=True, slots=True)
class TextQuality:
    """Whether a document's text is usable, and why not when it is not."""

    usable: bool
    reason: str | None = None


def assess_extracted_text(text: str | None) -> TextQuality:
    """Classify extracted text as usable or as needing OCR."""
    stripped = (text or "").strip()
    if len(stripped) < _MIN_TEXT_CHARS:
        return TextQuality(False, "too-short")

    if len(_CID_RE.findall(stripped)) > _MAX_CID_TOKENS:
        return TextQuality(False, "glyph-noise")

    private_use = sum(1 for char in stripped if _is_private_use(char))
    if private_use / len(stripped) > _MAX_PRIVATE_USE_RATIO:
        return TextQuality(False, "legacy-font")

    # The answer surface is English; Sinhala/Tamil editions cannot ground an
    # English answer and otherwise flood retrieval with near-duplicate text.
    letters = [char for char in stripped if char.isalpha()]
    latin = sum(1 for char in letters if char.isascii())
    if letters and latin / len(letters) < _MIN_LATIN_LETTER_RATIO:
        return TextQuality(False, "non-english")

    return TextQuality(True)


def _is_private_use(char: str) -> bool:
    return unicodedata.category(char) in {"Co", "Cn", "Cs"}
