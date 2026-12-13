"""The exact chunks shown to the model, numbered ``[1]``..``[n]``.

One list, one numbering: block ``n`` is ``chunks[n - 1]``. Citation resolution
uses this same object, so a ``[n]`` marker can never point at a chunk the model
did not see under that number.
"""

from __future__ import annotations

import dataclasses

from lankatax_ai.backend.rag.types import RetrievalResult

__all__ = ["Evidence", "format_block"]


def format_block(index: int, result: RetrievalResult) -> str:
    """Render one context block; ``index`` is the number the model must cite."""
    metadata = result.metadata
    details = [str(metadata.get("document_title") or "Unknown")]
    published = metadata.get("published_at")
    if isinstance(published, str) and published:
        details.append(published)
    page_start = metadata.get("page_start")
    page_end = metadata.get("page_end")
    if metadata.get("document_kind") == "pdf" and page_start is not None:
        if page_end and page_end != page_start:
            details.append(f"p.{page_start}-{page_end}")
        else:
            details.append(f"p.{page_start}")
    url = metadata.get("from_url")
    if url:
        details.append(str(url))
    return f"[{index}] [Source: {', '.join(details)}]\n{result.content}"


@dataclasses.dataclass(frozen=True, slots=True)
class Evidence:
    """The retrieved chunks that make up the answer context, in citation order."""

    chunks: tuple[RetrievalResult, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.chunks)

    @property
    def text(self) -> str:
        return "\n\n".join(
            format_block(index, chunk) for index, chunk in enumerate(self.chunks, start=1)
        )

    @property
    def best_score(self) -> float:
        return max((chunk.score for chunk in self.chunks), default=0.0)

    def chunk(self, number: int) -> RetrievalResult | None:
        """The chunk a ``[number]`` marker refers to, or ``None`` if out of range."""
        if 1 <= number <= len(self.chunks):
            return self.chunks[number - 1]
        return None
