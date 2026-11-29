from __future__ import annotations

import logging

import tiktoken

from lankatax_ai.backend.rag.types import RetrievalResult
from lankatax_ai.backend.utils import cosine_similarity

logger = logging.getLogger(__name__)


class ContextBuilder:
    def __init__(
        self,
        token_budget: int = 3000,
        dedup_threshold: float = 0.6,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.token_budget = token_budget
        self.dedup_threshold = dedup_threshold
        self._embedding_model = embedding_model
        self._encoder = tiktoken.encoding_for_model(embedding_model)

    def select(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Chunks that fit in the context, in the order they will be numbered.

        Callers that resolve ``[n]`` citations must use this same list, because
        the numbers the model sees are positions in it, not in the raw results.
        """
        deduped = self._deduplicate(results)
        ordered = self._order_chunks(deduped)

        selected: list[RetrievalResult] = []
        tokens_used = 0
        for r in ordered:
            chunk_tokens = self._count_tokens(self._format_chunk(r, len(selected) + 1))
            if tokens_used + chunk_tokens > self.token_budget:
                logger.debug(
                    "Skipping chunk: %d tokens would exceed budget (%d/%d)",
                    chunk_tokens,
                    tokens_used,
                    self.token_budget,
                )
                continue
            selected.append(r)
            tokens_used += chunk_tokens

        logger.info("Built context: %d chunks, %d tokens", len(selected), tokens_used)
        return selected

    def build(self, results: list[RetrievalResult]) -> str:
        return self.render(self.select(results))

    def render(self, selected: list[RetrievalResult]) -> str:
        """Render numbered blocks; block ``n`` is ``selected[n - 1]``."""
        return "\n\n".join(
            self._format_chunk(result, index) for index, result in enumerate(selected, start=1)
        )

    def _deduplicate(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        kept: list[RetrievalResult] = []
        for r in results:
            is_duplicate = False
            for existing in kept:
                if r.embedding is not None and existing.embedding is not None:
                    sim = cosine_similarity(r.embedding, existing.embedding)
                    if sim > self.dedup_threshold:
                        is_duplicate = True
                        break
            if not is_duplicate:
                kept.append(r)
        return kept

    def _order_chunks(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Most relevant chunk first, so ``[1]`` is the best evidence."""
        return sorted(results, key=lambda r: r.score, reverse=True)

    def _count_tokens(self, text: str) -> int:
        return len(self._encoder.encode(text))

    def _format_chunk(self, result: RetrievalResult, index: int) -> str:
        title = result.metadata.get("document_title", "Unknown")
        url = result.metadata.get("from_url", "")
        kind = result.metadata.get("document_kind", "page")
        page_start = result.metadata.get("page_start")
        page_end = result.metadata.get("page_end")

        parts = [title]
        if kind == "pdf" and page_start is not None:
            if page_end and page_end != page_start:
                parts.append(f"p.{page_start}-{page_end}")
            else:
                parts.append(f"p.{page_start}")
        if url:
            parts.append(url)

        source_line = f"[Source: {', '.join(parts)}]"
        return f"[{index}] {source_line}\n{result.content}"
