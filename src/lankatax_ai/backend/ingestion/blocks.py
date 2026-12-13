"""Turn a stored document into ordered blocks with heading detection.

HTML keeps its structure; PDFs are reduced to text lines with in-band page
markers, so headings there come from numbering and typographic patterns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup as bs
from bs4.element import Tag

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.page_marker import split_pages
from lankatax_ai.backend.ingestion.types import BlockType
from lankatax_ai.backend.scraper.tables import table_rows
from lankatax_ai.backend.types import DocumentKind

__all__ = ["Block", "classify_heading", "document_blocks"]

_HEADING_TAGS = {f"h{level}": level for level in range(1, 7)}
# Containers are deliberately excluded: raw_html keeps the selector wrapper,
# and parsing it as a paragraph would duplicate every child block.
_CONTENT_TAGS = [*_HEADING_TAGS, "p", "table", "ul", "ol", "caption"]
_CONTAINER_TAGS = {"table", "ul", "ol"}

_PART_RE = re.compile(r"^(?:PART|CHAPTER|SCHEDULE|APPENDIX|ANNEX)\b", re.IGNORECASE)
_NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][A-Za-z0-9 ,.'()&/–-]*)$")
_ALLCAPS_RE = re.compile(r"^[A-Z][A-Z0-9 &'’,\-–/()]{2,78}$")
_ENUMERATOR_RE = re.compile(r"^(?:\(\d+\)|\d+\)|\([a-zA-Z]\)|[a-zA-Z]\))\s")
_TERMINAL_RE = re.compile(r"[.;:]$")
_LETTER_RE = re.compile(r"[A-Za-z]")

_MAX_HEADING_WORDS = 12
_MAX_HEADING_CHARS = 100


@dataclass(slots=True)
class Block:
    """One ordered unit of a document."""

    kind: BlockType
    text: str
    level: int | None = None
    header: str | None = None
    rows: list[str] = field(default_factory=list)
    page: int | None = None
    preamble: str | None = None


def _clean(text: str) -> str:
    return " ".join(text.split())


def _heading_level(text: str) -> int | None:
    """Return a heading level for a standalone line, or ``None`` for prose."""
    text = _clean(text)
    if not text or len(text) > _MAX_HEADING_CHARS:
        return None
    if len(text.split()) > _MAX_HEADING_WORDS:
        return None
    if _ENUMERATOR_RE.match(text):
        return None
    if _PART_RE.match(text):
        return 1
    numbered = _NUMBERED_RE.match(text)
    if numbered and not _TERMINAL_RE.search(text) and int(numbered.group(1).split(".")[0]) < 1900:
        depth = numbered.group(1).count(".") + 1
        return min(2 + depth - 1, 6)
    if _ALLCAPS_RE.match(text) and len(_LETTER_RE.findall(text)) >= 3:
        return 2
    return None


def classify_heading(text: str, tag_level: int | None = None) -> int | None:
    """Classify a block as a heading; an explicit HTML level always wins."""
    if tag_level is not None:
        return tag_level
    return _heading_level(text)


def _is_table_preamble(row: Tag) -> bool:
    """A colspan row holding prose/list content is a caption, not a data row."""
    cells = row.find_all(["th", "td"])
    if len(cells) != 1:
        return False
    cell = cells[0]
    text = _clean(cell.get_text(" ", strip=True))
    has_blocks = cell.find(["ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "p"]) is not None
    return has_blocks or len(text) > 200


def _table_block(element: Tag) -> Block | None:
    trs = list(element.find_all("tr"))
    preamble: str | None = None
    if trs and _is_table_preamble(trs[0]):
        preamble = _clean(trs[0].get_text(" ", strip=True))
        trs = trs[1:]

    rows = [line for line in table_rows(element).splitlines() if line.strip()]
    if preamble and rows:
        rows = rows[1:]
    if not rows:
        if not preamble:
            return None
        return Block(kind=BlockType.paragraph, text=preamble)

    first_row = trs[0] if trs else None
    has_header = first_row is not None and any(
        cell.name == "th" for cell in first_row.find_all(["th", "td"])
    )
    header = rows[0] if has_header else None
    body = rows[1:] if has_header else rows
    text = "\n".join(rows)
    return Block(
        kind=BlockType.table,
        text=text,
        header=header,
        rows=body,
        preamble=preamble,
    )


def _list_block(element: Tag) -> Block | None:
    items = [_clean(item.get_text(" ", strip=True)) for item in element.find_all("li")]
    items = [item for item in items if item]
    if not items:
        return None
    return Block(kind=BlockType.list, text="\n".join(items), rows=items)


def _is_bold_heading(element: Tag) -> bool:
    bold = element.find(["strong", "b"])
    if bold is None:
        return False
    whole = _clean(element.get_text(" ", strip=True))
    inner = _clean(bold.get_text(" ", strip=True))
    if not whole or whole != inner:
        return False
    return len(whole.split()) <= _MAX_HEADING_WORDS


def _html_blocks(raw_html: str) -> list[Block]:
    soup = bs(raw_html, "html.parser")
    blocks: list[Block] = []
    for element in soup.find_all(_CONTENT_TAGS):
        if element.find_parent(list(_CONTAINER_TAGS)) is not None:
            continue
        name = element.name
        if name in _HEADING_TAGS:
            text = _clean(element.get_text(" ", strip=True))
            if text:
                blocks.append(Block(BlockType.heading, text, level=_HEADING_TAGS[name]))
            continue
        if name == "table":
            block = _table_block(element)
            if block is not None:
                blocks.append(block)
            continue
        if name in {"ul", "ol"}:
            block = _list_block(element)
            if block is not None:
                blocks.append(block)
            continue
        text = _clean(element.get_text(" ", strip=True))
        if not text:
            continue
        if name == "p" and _is_bold_heading(element):
            level = _heading_level(text) or 2
            blocks.append(Block(BlockType.heading, text, level=level))
            continue
        heading_level = _heading_level(text)
        if heading_level is not None and name in {"p", "div", "caption"}:
            blocks.append(Block(BlockType.heading, text, level=heading_level))
        else:
            blocks.append(Block(BlockType.paragraph, text))
    return blocks


def _text_blocks(raw_text: str, *, page: int | None = None) -> list[Block]:
    """Split plain text into headings and paragraphs, one line per heading."""
    blocks: list[Block] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(Block(BlockType.paragraph, _clean(" ".join(paragraph)), page=page))
            paragraph.clear()

    for raw_line in raw_text.splitlines():
        line = _clean(raw_line)
        if not line:
            flush()
            continue
        level = _heading_level(line)
        if level is not None:
            flush()
            blocks.append(Block(BlockType.heading, line, level=level, page=page))
            continue
        paragraph.append(line)
    flush()
    return blocks


def _pdf_blocks(raw_text: str) -> list[Block]:
    blocks: list[Block] = []
    for page, body in split_pages(raw_text):
        blocks.extend(_text_blocks(body, page=page))
    return blocks


def document_blocks(doc: Document) -> list[Block]:
    """Return the document's blocks in reading order."""
    if doc.document_kind == DocumentKind.page.value:
        blocks = _html_blocks(doc.raw_html or "")
        if not blocks and doc.raw_text.strip():
            blocks = _text_blocks(doc.raw_text)
        return blocks
    if doc.document_kind == DocumentKind.pdf.value:
        return _pdf_blocks(doc.raw_text)
    raise ValueError(f"Unknown document kind: {doc.document_kind}")
