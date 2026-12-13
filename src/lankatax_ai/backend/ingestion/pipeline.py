"""Document ingestion: chunk, embed and store.

The engine behind :mod:`lankatax_ai.backend.services.ingest` and the Hatchet
ingest jobs. Each document is chunked, embedded and persisted atomically; a
caller owns the session and collaborators and consumes the per-document
:class:`~lankatax_ai.backend.ingestion.types.IngestBatch` stream.
"""

import logging
from collections.abc import AsyncGenerator
from uuid import UUID

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.documents.quality import TextQuality, assess_extracted_text
from lankatax_ai.backend.ingestion.chunker import chunk_document
from lankatax_ai.backend.ingestion.embedder import embed_chunks
from lankatax_ai.backend.ingestion.types import (
    ChunkConfig,
    DocumentEmbeddings,
    IngestBatch,
    IngestionRepository,
)
from lankatax_ai.backend.types import DocumentKind

logger = logging.getLogger(__name__)


async def ingest_one(
    repo: IngestionRepository,
    doc: Document,
    config: ChunkConfig,
    embeddings: DocumentEmbeddings,
    *,
    max_batch_tokens: int = 8000,
    remaining_tokens: int | None = None,
) -> tuple[int, int, bool]:
    """Chunk, embed and persist one document.

    Returns ``(chunk count, tokens, budget_exhausted)``. The budget check happens
    after chunking and before embedding, so an over-budget document spends no
    embedding tokens and writes nothing.
    """
    logger.info("Ingesting doc %s — %s", doc.id, doc.title or doc.url)
    chunks = chunk_document(doc, config)
    tokens_used = sum(c.token_count for c in chunks)
    if remaining_tokens is not None and tokens_used > remaining_tokens:
        logger.warning(
            "Stopping ingest for doc %s: %d tokens exceeds remaining budget %d",
            doc.id,
            tokens_used,
            remaining_tokens,
        )
        return 0, 0, True

    embedded = await embed_chunks(embeddings, chunks, max_batch_tokens=max_batch_tokens)
    deleted = await repo.replace_chunks(doc.id, embedded)
    logger.debug("Deleted %d old chunks for doc %s", deleted, doc.id)
    await repo.mark_ingested(doc.id, doc.content_hash)
    logger.info("Done doc %s — %d chunks, %d tokens", doc.id, len(embedded), tokens_used)
    return len(embedded), tokens_used, False


async def ingest_batches(
    repo: IngestionRepository,
    doc_ids: list[UUID],
    config: ChunkConfig,
    embeddings: DocumentEmbeddings,
    *,
    max_batch_tokens: int = 8000,
    max_tokens: int | None = None,
) -> AsyncGenerator[IngestBatch]:
    """Yield one result per document, committing each successful document.

    Consumers stop by breaking/closing the iterator. The token budget is checked
    before embedding; an over-budget document yields a terminal sentinel.
    """
    logger.info("Starting ingestion of %d documents", len(doc_ids))
    total_tokens = 0

    for doc_id in doc_ids:
        try:
            doc = await repo.get_document(doc_id)
            if doc is None:
                logger.warning("Document %s not found, skipping", doc_id)
                yield IngestBatch(doc_id, str(doc_id), 0, 0, "not found")
                continue

            document_id = doc.id
            title = doc.title or doc.url
            remaining = None if max_tokens is None else max_tokens - total_tokens
            if remaining is not None and remaining <= 0:
                yield IngestBatch(
                    document_id,
                    title,
                    0,
                    0,
                    "token budget exhausted",
                    budget_exhausted=True,
                )
                return

            quality = (
                assess_extracted_text(doc.raw_text)
                if doc.document_kind == DocumentKind.pdf.value
                else TextQuality(True)
            )
            if not quality.usable:
                reason = quality.reason or "unusable"
                logger.warning(
                    "Quarantining doc %s (%s): extracted text is unusable", document_id, reason
                )
                await repo.quarantine(document_id, reason)
                await repo.commit()
                yield IngestBatch(document_id, title, 0, 0, quarantine=reason)
                continue

            chunk_count, tokens_used, budget_exhausted = await ingest_one(
                repo,
                doc,
                config,
                embeddings,
                max_batch_tokens=max_batch_tokens,
                remaining_tokens=remaining,
            )
            if budget_exhausted:
                yield IngestBatch(
                    document_id,
                    title,
                    0,
                    0,
                    "token budget exhausted",
                    budget_exhausted=True,
                )
                return

            await repo.commit()
            total_tokens += tokens_used
            yield IngestBatch(document_id, title, chunk_count, tokens_used)
        except Exception as error:
            logger.exception("Failed to ingest doc %s", doc_id)
            await repo.rollback()
            yield IngestBatch(doc_id, str(doc_id), 0, 0, str(error))
