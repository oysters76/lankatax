import dataclasses
from enum import Enum
from typing import Protocol
from uuid import UUID

from lankatax_ai.backend.db.models import Document
from lankatax_ai.backend.types import DocumentKind


class BlockType(Enum):
    heading = "heading"
    paragraph = "paragraph"
    table = "table"
    list = "list"
    caption = "caption"


@dataclasses.dataclass
class ChunkCitationMeta:
    from_url: str
    document_title: str
    document_kind: DocumentKind
    order: int = 0
    page_start: int | None = None
    page_end: int | None = None
    heading_path: list[str] = dataclasses.field(default_factory=list)
    boundary: str | None = None


@dataclasses.dataclass
class Chunk:
    content: str
    citation: ChunkCitationMeta
    token_count: int
    embedding: list[float] | None = None


@dataclasses.dataclass
class ChunkConfig:
    max_tokens: int = 512
    overlap_tokens: int = 75

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")


@dataclasses.dataclass(slots=True)
class IngestionResult:
    docs_processed: int = 0
    chunks_created: int = 0
    errors: list[str] = dataclasses.field(default_factory=list)
    quarantined: int = 0
    tokens_used: int = 0
    budget_exhausted: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class IngestBatch:
    """The result of committing, or failing, one document."""

    document_id: UUID
    title: str
    chunks_created: int
    tokens_used: int
    error: str | None = None
    budget_exhausted: bool = False
    # Set when the document's text is unusable and it was withheld from the index.
    quarantine: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class IngestionStatus:
    total_documents: int
    pending: int
    ingested: int


class DocumentEmbeddings(Protocol):
    """The slice of an embeddings client the ingestion pipeline needs."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...


class IngestionRepository(Protocol):
    """Persistence the ingestion pipeline needs.

    The repository is also the unit of work: the orchestrator commits after each
    document and rolls back a failed one through it, so the same flow works
    whether the caller passes a request-scoped session or a fresh one.
    """

    async def get_document(self, document_id: UUID) -> Document | None: ...

    async def pending_document_ids(self) -> list[UUID]: ...

    async def all_document_ids(self) -> list[UUID]: ...

    async def status(self) -> IngestionStatus: ...

    async def replace_chunks(self, document_id: UUID, chunks: list[Chunk]) -> int: ...

    async def quarantine(self, document_id: UUID, reason: str) -> None: ...

    async def mark_ingested(self, document_id: UUID, content_hash: str) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...
