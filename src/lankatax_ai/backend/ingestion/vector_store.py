import dataclasses
import json
import logging
import uuid
from typing import Any, cast

from sqlalchemy import delete
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from lankatax_ai.backend.db.models import Chunk as ChunkModel
from lankatax_ai.backend.ingestion.types import Chunk
from lankatax_ai.backend.utils import EnumEncoder

logger = logging.getLogger(__name__)


async def store_chunks(session: AsyncSession, document_id: uuid.UUID, chunks: list[Chunk]) -> None:
    models = [
        ChunkModel(
            document_id=document_id,
            content=c.content,
            embedding=c.embedding,
            chunk_index=i,
            metadata_json=json.loads(json.dumps(dataclasses.asdict(c.citation), cls=EnumEncoder)),
            token_count=c.token_count,
        )
        for i, c in enumerate(chunks)
    ]
    session.add_all(models)
    logger.debug("Stored %d chunks for doc %s", len(models), document_id)


async def delete_chunks_by_document_id(session: AsyncSession, document_id: uuid.UUID) -> int:
    result = await session.execute(delete(ChunkModel).where(ChunkModel.document_id == document_id))
    deleted = cast(CursorResult[Any], result).rowcount
    logger.debug("Deleted %d chunks for doc %s", deleted, document_id)
    return deleted
