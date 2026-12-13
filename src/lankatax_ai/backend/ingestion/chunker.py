"""Heading/section-based chunking.

Sections are hard boundaries: a chunk never mixes two headings. Tables and
lists stay whole where they fit and are split only at row/item boundaries.
Every chunk repeats the document title and heading path so it remains
self-describing once retrieved.
"""

from __future__ import annotations

import logging
import re

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.ingestion.blocks import Block, classify_heading, document_blocks
from lankatax_ai.backend.ingestion.types import (
    BlockType,
    Chunk,
    ChunkCitationMeta,
    ChunkConfig,
)
from lankatax_ai.backend.types import DocumentKind

__all__ = ["chunk_document", "token_size"]

logger = logging.getLogger(__name__)

# Tables stay small enough that one row group is about one topic; the token cap
# alone would put a whole directory-style table into one embedding.
_TABLE_MAX_ROWS = 10

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(\[])")
_ABBREVIATION_RE = re.compile(
    r"(?:\b(?:rs|no|nos|mr|mrs|ms|dr|prof|sec|sect|art|etc|e\.g|i\.e|vs|viz)\.)$",
    re.IGNORECASE,
)


def token_size(text: str) -> int:
    return len(text.split())


def _heading_path(stack: list[tuple[int, str]]) -> list[str]:
    return [text for _, text in stack]


def _prefix(doc: Document, path: list[str]) -> str:
    labels: list[str] = []
    for label in [doc.title or doc.url, *path]:
        label = " ".join(label.split())
        if label and (not labels or labels[-1].casefold() != label.casefold()):
            labels.append(label)
    return " > ".join(labels)


def _join_sentences(parts: list[str]) -> str:
    merged: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if merged and _ABBREVIATION_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return " ".join(merged)


def _split_paragraph(text: str, budget: int, overlap: int) -> list[str]:
    """Split one oversized paragraph at sentence boundaries with overlap."""
    sentences = _join_sentences(_SENTENCE_RE.split(text))
    groups: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        size = token_size(sentence)
        if current and current_tokens + size > budget:
            groups.append(" ".join(current))
            carry = " ".join(" ".join(current).split()[-overlap:]) if overlap else ""
            current = [carry] if carry else []
            current_tokens = token_size(carry)
        current.append(sentence)
        current_tokens += size
    if current:
        groups.append(" ".join(current))
    return groups


def _make_chunk(
    doc: Document,
    config: ChunkConfig,
    content: str,
    *,
    order: int,
    heading_path: list[str],
    boundary: str,
    page_start: int | None = None,
    page_end: int | None = None,
) -> Chunk:
    return Chunk(
        content=content,
        citation=ChunkCitationMeta(
            from_url=doc.url,
            document_title=doc.title,
            document_kind=DocumentKind(doc.document_kind),
            order=order,
            page_start=page_start,
            page_end=page_end,
            heading_path=heading_path,
            boundary=boundary,
        ),
        token_count=token_size(content),
    )


class _Builder:
    def __init__(self, doc: Document, config: ChunkConfig) -> None:
        self.doc = doc
        self.config = config
        self.chunks: list[Chunk] = []
        self.stack: list[tuple[int, str]] = []
        self.buffer: list[Block] = []

    def add(self, block: Block, *, boundary: str, order: int | None = None) -> None:
        path = _heading_path(self.stack)
        prefix = _prefix(self.doc, path)
        content = f"{prefix}\n\n{block.text}" if prefix else block.text
        if token_size(content) > self.config.max_tokens:
            logger.debug("Block exceeds budget; keeping it whole: %s", block.text[:80])
        self.chunks.append(
            _make_chunk(
                self.doc,
                self.config,
                content,
                order=len(self.chunks),
                heading_path=path,
                boundary=boundary,
                page_start=block.page,
                page_end=block.page,
            )
        )

    def flush(self) -> None:
        if not self.buffer:
            return
        path = _heading_path(self.stack)
        prefix = _prefix(self.doc, path)
        prefix_tokens = token_size(prefix)
        budget = max(1, self.config.max_tokens - prefix_tokens - 2)

        current: list[str] = []
        current_tokens = 0
        page_start: int | None = None
        page_end: int | None = None

        def emit(text: str, boundary: str) -> None:
            nonlocal page_start, page_end
            content = f"{prefix}\n\n{text}" if prefix else text
            self.chunks.append(
                _make_chunk(
                    self.doc,
                    self.config,
                    content,
                    order=len(self.chunks),
                    heading_path=path,
                    boundary=boundary,
                    page_start=page_start,
                    page_end=page_end,
                )
            )
            page_start = None
            page_end = None

        for block in self.buffer:
            size = token_size(block.text)
            if current and current_tokens + size > budget:
                emit("\n".join(current), "heading")
                current = []
                current_tokens = 0
            if size > budget:
                if current:
                    emit("\n".join(current), "heading")
                    current = []
                    current_tokens = 0
                page_start = block.page
                page_end = block.page
                for part in _split_paragraph(
                    block.text, budget, min(self.config.overlap_tokens, max(0, budget - 1))
                ):
                    emit(part, "split")
                continue
            if not current:
                page_start = block.page
            page_end = block.page or page_end
            current.append(block.text)
            current_tokens += size

        if current:
            emit("\n".join(current), "heading")
        self.buffer.clear()


def _table_chunks(builder: _Builder, block: Block) -> None:
    header = block.header
    rows = block.rows
    path = _heading_path(builder.stack)
    prefix = _prefix(builder.doc, path)
    budget = max(1, builder.config.max_tokens - token_size(prefix) - 2)
    header_tokens = token_size(header) if header else 0

    def emit(lines: list[str]) -> None:
        text = "\n".join(lines)
        content = f"{prefix}\n\n{text}" if prefix else text
        builder.chunks.append(
            _make_chunk(
                builder.doc,
                builder.config,
                content,
                order=len(builder.chunks),
                heading_path=path,
                boundary="table",
                page_start=block.page,
                page_end=block.page,
            )
        )

    group: list[str] = []
    group_tokens = header_tokens
    for row in rows:
        size = token_size(row)
        over_budget = group and group_tokens + size > budget
        over_rows = len(group) >= _TABLE_MAX_ROWS
        if over_budget or over_rows:
            emit(([header] if header else []) + group)
            group = []
            group_tokens = header_tokens
        group.append(row)
        group_tokens += size
    if group:
        emit(([header] if header else []) + group)
    elif header:
        emit([header])


def _list_chunks(builder: _Builder, block: Block) -> None:
    path = _heading_path(builder.stack)
    prefix = _prefix(builder.doc, path)
    budget = max(1, builder.config.max_tokens - token_size(prefix) - 2)
    group: list[str] = []
    group_tokens = 0
    for item in block.rows:
        size = token_size(item)
        if group and group_tokens + size > budget:
            text = "\n".join(group)
            builder.add(
                Block(BlockType.list, text, page=block.page),
                boundary="list",
            )
            group = []
            group_tokens = 0
        group.append(item)
        group_tokens += size
    if group:
        builder.add(
            Block(BlockType.list, "\n".join(group), page=block.page),
            boundary="list",
        )


def chunk_document(doc: Document, config: ChunkConfig) -> list[Chunk]:
    """Chunk one document at heading boundaries, keeping tables atomic."""
    blocks = document_blocks(doc)
    builder = _Builder(doc, config)

    for block in blocks:
        level = block.level
        if block.kind is BlockType.heading or level is not None:
            builder.flush()
            heading_level = classify_heading(block.text, level) or 2
            while builder.stack and builder.stack[-1][0] >= heading_level:
                builder.stack.pop()
            builder.stack.append((heading_level, block.text))
            continue

        if block.kind is BlockType.table:
            builder.flush()
            if block.preamble:
                builder.add(
                    Block(BlockType.paragraph, block.preamble, page=block.page),
                    boundary="preamble",
                )
            _table_chunks(builder, block)
        elif block.kind is BlockType.list:
            builder.flush()
            _list_chunks(builder, block)
        else:
            builder.buffer.append(block)

    builder.flush()
    logger.debug("Produced %d chunks for %s", len(builder.chunks), doc.url)
    return builder.chunks
