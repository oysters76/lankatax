from __future__ import annotations

import dataclasses
import logging
import re
from uuid import UUID

from langchain_openai import OpenAIEmbeddings
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from lankatax_ai.backend.db.models import Chunk, Document
from lankatax_ai.backend.rag.metadata_filter import MetadataFilters, apply_metadata_filters
from lankatax_ai.backend.rag.types import RetrievalResult
from lankatax_ai.backend.types import SearchMode

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "whose",
        "how",
        "does",
        "did",
        "the",
        "and",
        "for",
        "from",
        "with",
        "are",
        "was",
        "were",
        "can",
        "should",
        "must",
        "under",
        "about",
        "apply",
        "applies",
        "there",
        "this",
        "that",
        "have",
        "has",
        "into",
        "each",
        "any",
        "all",
    }
)


def _heading_tokens(query: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", query.casefold())
        if len(token) >= 3 and token not in _STOPWORDS
    ]


class HybridRetriever:
    CANDIDATE_MULTIPLIER: int = 8
    KEYWORD_SEARCH_THRESHOLD = 0.05

    def __init__(
        self, session: AsyncSession, embed_model: OpenAIEmbeddings, *, vector_weight: float = 0.7
    ):
        self.session = session
        self.embed_model = embed_model
        self.vector_weight = vector_weight

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = SearchMode.hybrid,
        top_k: int = 5,
        candidate_k: int | None = None,
        filters: MetadataFilters | None = None,
        include_embeddings: bool = False,
    ) -> list[RetrievalResult]:
        """Search the chunk index.

        ``top_k`` is the final answer size. ``candidate_k`` optionally requests a
        larger pool (up to that many results) for downstream reranking; it must be
        greater than or equal to ``top_k``. Hybrid mode fetches
        ``CANDIDATE_MULTIPLIER`` rows per source for the chosen pool size.
        """
        if candidate_k is not None and candidate_k < top_k:
            raise ValueError(f"candidate_k ({candidate_k}) must be >= top_k ({top_k})")
        limit = candidate_k if candidate_k is not None else top_k
        filters = filters or MetadataFilters()
        logger.info(
            "Search query=%r mode=%s top_k=%d candidate_k=%s limit=%d filters=%s",
            query,
            mode.value,
            top_k,
            candidate_k,
            limit,
            filters,
        )

        query_embedding = None
        if mode != SearchMode.keyword:
            query_embedding = await self.embed_model.aembed_query(query)

        if mode == SearchMode.hybrid:
            assert query_embedding is not None
            pool = limit * self.CANDIDATE_MULTIPLIER
            logger.debug("Hybrid pool=%d rows per source", pool)
            vector_results = await self._vector_search(
                query_embedding, pool, filters, include_embeddings
            )
            keyword_results = await self._keyword_search(query, pool, filters, include_embeddings)
            heading_results = await self._heading_search(query, pool, filters, include_embeddings)
            results = self._merge_results(vector_results, keyword_results)
            results = self._merge_results(results, heading_results)
        elif mode == SearchMode.vector:
            assert query_embedding is not None
            results = await self._vector_search(query_embedding, limit, filters, include_embeddings)
        elif mode == SearchMode.keyword:
            results = await self._keyword_search(query, limit, filters, include_embeddings)
        else:
            raise ValueError(f"Unknown search mode: {mode}")

        results = sorted(results, key=lambda r: r.score, reverse=True)[:limit]
        logger.info(
            "Returning %d results (top score=%.3f)",
            len(results),
            results[0].score if results else 0.0,
        )
        return results

    async def _vector_search(
        self,
        embedding: list[float],
        top_k: int,
        filters: MetadataFilters,
        include_embeddings: bool = False,
    ) -> list[RetrievalResult]:
        distance = Chunk.embedding.cosine_distance(embedding).label("distance")
        columns = [
            Chunk.id,
            Chunk.document_id,
            Chunk.content,
            Chunk.metadata_json,
            Document.published_at,
            distance,
        ]
        if include_embeddings:
            columns.append(Chunk.embedding)
        stmt = select(*columns).join(Document, Chunk.document_id == Document.id)
        stmt = apply_metadata_filters(stmt, filters)
        stmt = stmt.order_by(distance).limit(top_k)
        rows = (await self.session.execute(stmt)).mappings().all()
        logger.debug("Vector search returned %d candidates", len(rows))
        return [
            RetrievalResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                content=row["content"],
                score=max(0.0, 1.0 - row["distance"]),
                vector_score=max(0.0, 1.0 - row["distance"]),
                keyword_score=None,
                metadata={
                    **(row["metadata_json"] or {}),
                    "published_at": (
                        row["published_at"].isoformat() if row["published_at"] else None
                    ),
                },
                embedding=list(row["embedding"]) if include_embeddings else None,
            )
            for row in rows
        ]

    async def _keyword_search(
        self, query: str, top_k: int, filters: MetadataFilters, include_embeddings: bool = False
    ) -> list[RetrievalResult]:
        sim = func.similarity(Chunk.content, query).label("sim")
        columns = [
            Chunk.id,
            Chunk.document_id,
            Chunk.content,
            Chunk.metadata_json,
            Document.published_at,
            sim,
        ]
        if include_embeddings:
            columns.append(Chunk.embedding)
        stmt = select(*columns).join(Document, Chunk.document_id == Document.id)
        stmt = apply_metadata_filters(stmt, filters)
        stmt = stmt.where(func.similarity(Chunk.content, query) > self.KEYWORD_SEARCH_THRESHOLD)
        stmt = stmt.order_by(sim.desc()).limit(top_k)

        rows = (await self.session.execute(stmt)).mappings().all()
        logger.debug("Keyword search returned %d candidates", len(rows))
        return [
            RetrievalResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                content=row["content"],
                score=float(row["sim"]),
                vector_score=None,
                keyword_score=float(row["sim"]),
                metadata={
                    **(row["metadata_json"] or {}),
                    "published_at": (
                        row["published_at"].isoformat() if row["published_at"] else None
                    ),
                },
                embedding=list(row["embedding"]) if include_embeddings else None,
            )
            for row in rows
        ]

    async def _heading_search(
        self,
        query: str,
        top_k: int,
        filters: MetadataFilters,
        include_embeddings: bool = False,
    ) -> list[RetrievalResult]:
        """Fetch chunks whose document title or heading names the query's terms.

        Embeddings score table after table similarly; a chunk whose own heading
        is "Tax Rates for ... Individuals" should still compete for a rate
        question even when the approximate vector index buries it.
        """
        tokens = _heading_tokens(query)
        if not tokens:
            return []
        heading = Chunk.metadata_json["heading_path"].astext
        conditions = [
            Document.title.ilike(f"%{token}%") | heading.ilike(f"%{token}%") for token in tokens
        ]
        matches: ColumnElement[int] = case((conditions[0], 1), else_=0)
        for condition in conditions[1:]:
            matches = matches + case((condition, 1), else_=0)
        columns = [
            Chunk.id,
            Chunk.document_id,
            Chunk.content,
            Chunk.metadata_json,
            Document.published_at,
            matches.label("matches"),
        ]
        if include_embeddings:
            columns.append(Chunk.embedding)
        stmt = select(*columns).join(Document, Chunk.document_id == Document.id)
        stmt = apply_metadata_filters(stmt, filters)
        stmt = stmt.where(matches > 0).order_by(matches.desc()).limit(top_k)
        rows = (await self.session.execute(stmt)).mappings().all()
        logger.debug("Heading search returned %d candidates", len(rows))
        return [
            RetrievalResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                content=row["content"],
                score=min(1.0, float(row["matches"]) / len(tokens)),
                vector_score=None,
                keyword_score=min(1.0, float(row["matches"]) / len(tokens)),
                metadata={
                    **(row["metadata_json"] or {}),
                    "published_at": (
                        row["published_at"].isoformat() if row["published_at"] else None
                    ),
                },
                embedding=list(row["embedding"]) if include_embeddings else None,
            )
            for row in rows
        ]

    def _merge_results(
        self, vector_results: list[RetrievalResult], keyword_results: list[RetrievalResult]
    ) -> list[RetrievalResult]:
        merged: dict[UUID, RetrievalResult] = {}
        for r in vector_results:
            merged[r.chunk_id] = dataclasses.replace(r)
        for r in keyword_results:
            if r.chunk_id in merged:
                merged[r.chunk_id].keyword_score = r.keyword_score
            else:
                merged[r.chunk_id] = dataclasses.replace(r)
        for r in merged.values():
            vs = r.vector_score or 0.0
            ks = r.keyword_score or 0.0
            r.score = (self.vector_weight * vs) + ((1 - self.vector_weight) * ks)

        logger.debug(
            "Merge: %d vector + %d keyword → %d unique",
            len(vector_results),
            len(keyword_results),
            len(merged),
        )
        return list(merged.values())
