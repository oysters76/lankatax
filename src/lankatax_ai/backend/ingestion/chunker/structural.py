import logging

from bs4 import BeautifulSoup as bs

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.page_marker import format_page_marker, split_pages
from lankatax_ai.backend.ingestion.chunker.common import (
    extract_pages_and_clean,
    make_chunk,
    merge_blocks_to_chunks,
)
from lankatax_ai.backend.ingestion.types import (
    BlockType,
    Chunk,
    ChunkConfig,
    RawBlock,
)
from lankatax_ai.backend.scraper.tables import table_rows
from lankatax_ai.backend.types import DocumentKind

RAW_BLOCK_MAP: dict[str, BlockType] = {
    "h1": BlockType.heading,
    "h2": BlockType.heading,
    "h3": BlockType.heading,
    "h4": BlockType.heading,
    "h5": BlockType.heading,
    "h6": BlockType.heading,
    "p": BlockType.paragraph,
    "table": BlockType.table,
    "ul": BlockType.unordered_list_block,
    "ol": BlockType.ordered_list_block,
    "caption": BlockType.caption,
}

ANCHOR_BLOCK_TYPES: set[BlockType] = {BlockType.heading}

logger = logging.getLogger(__name__)


def parse_html_to_blocks(raw_html: str) -> list[RawBlock]:
    soup = bs(raw_html, "html.parser")
    raw_blocks: list[RawBlock] = []
    for element in soup.find_all(RAW_BLOCK_MAP.keys()):
        btype = RAW_BLOCK_MAP[element.name]
        # A table read cell-by-cell loses which value belongs to which label;
        # keep each row on one line instead.
        text = table_rows(element) if btype is BlockType.table else element.get_text(strip=True)
        if not text:
            continue
        raw_blocks.append(RawBlock(block_type=btype, content=text))
    return raw_blocks


def group_blocks(blocks: list[RawBlock]) -> list[list[RawBlock]]:
    groups: list[list[RawBlock]] = []
    group: list[RawBlock] = []
    for block in blocks:
        if block.block_type in ANCHOR_BLOCK_TYPES:
            if group:
                groups.append(group)
            group = [block]
        else:
            group.append(block)
    if len(group) > 0:
        groups.append(group)
    return groups


def chunk_structural(doc: Document, config: ChunkConfig) -> list[Chunk]:
    logger.debug("Structural chunking %s (kind=%s)", doc.url, doc.document_kind)
    if doc.document_kind == DocumentKind.page.value:
        blocks = parse_html_to_blocks(doc.raw_html or "")
        groups = group_blocks(blocks)
        logger.debug("Parsed %d blocks into %d groups", len(blocks), len(groups))
        texts = _merge_with_tables_apart(groups, config)
        texts = _ensure_coverage(texts, doc.raw_text, config)
        return [make_chunk(t, doc, config, i) for i, t in enumerate(texts)]
    elif doc.document_kind == DocumentKind.pdf.value:
        pages = split_pages(doc.raw_text)
        blocks = [
            RawBlock(
                block_type=BlockType.paragraph,
                content=format_page_marker(page) + body,
            )
            for page, body in pages
            if body.strip()
        ]
        texts = [t for t in merge_blocks_to_chunks([blocks], config) if t.strip()]
        chunks = []
        for i, t in enumerate(texts):
            page_start, page_end, cleaned = extract_pages_and_clean(t)
            chunks.append(make_chunk(cleaned, doc, config, i, page_start, page_end))
        return chunks
    else:
        raise ValueError(f"Unknown document kind: {doc.document_kind}")


MIN_HTML_COVERAGE = 0.6


def _ensure_coverage(texts: list[str], raw_text: str, config: ChunkConfig) -> list[str]:
    """Fall back to the extracted text when the HTML blocks miss most of it.

    Some IRD pages render rows as bare text and ``<br>`` with no paragraph or
    table wrapper, so the block parser sees almost nothing while ``raw_text``
    holds the whole page. Losing that content silently is worse than chunking it
    without headings.
    """
    if not raw_text:
        return texts

    covered = sum(len(text) for text in texts)
    if covered >= MIN_HTML_COVERAGE * len(raw_text):
        return texts

    logger.warning(
        "HTML blocks cover %d of %d characters; chunking raw_text instead",
        covered,
        len(raw_text),
    )
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    blocks = [RawBlock(block_type=BlockType.paragraph, content=line) for line in lines]
    return merge_blocks_to_chunks([blocks], config)


MIN_TABLE_CHARS = 120


def _merge_with_tables_apart(groups: list[list[RawBlock]], config: ChunkConfig) -> list[str]:
    """Merge prose freely, but keep each table chunk on its own.

    A table merged into a 2k-character chunk is diluted by unrelated rows and its
    embedding stops matching questions about any single row: the corporate rate
    table inside the tax chart was unreachable by retrieval (it never entered the
    top 100 candidates) until tables got their own chunk. A one-row table rides
    with the surrounding prose instead of becoming a fragment.
    """
    units: list[list[list[RawBlock]]] = []
    buffer: list[list[RawBlock]] = []
    for group in groups:
        if any(block.block_type is BlockType.table for block in group):
            if buffer:
                units.append(buffer)
                buffer = []
            rendered = " ".join(merge_blocks_to_chunks([group], config))
            if len(rendered) < MIN_TABLE_CHARS:
                buffer.append(group)
                continue
            units.append([group])
        else:
            buffer.append(group)
    if buffer:
        units.append(buffer)

    return [text for unit in units for text in merge_blocks_to_chunks(unit, config)]
