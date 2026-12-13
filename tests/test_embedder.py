from __future__ import annotations

import pytest

from lankatax_ai.backend.ingestion.embedder import embed_chunks
from tests.helpers import make_chunk

pytestmark = pytest.mark.unit


class _FakeEmbeddings:
    def __init__(self, vectors_per_call: int | None = None):
        self.calls: list[list[str]] = []
        self._vectors_per_call = vectors_per_call

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        count = self._vectors_per_call if self._vectors_per_call is not None else len(texts)
        return [[float(index)] * 3 for index in range(count)]


async def test_batches_chunks_by_token_budget():
    chunks = [
        make_chunk(content="a", token_count=4, embedding=None),
        make_chunk(content="b", token_count=4, embedding=None),
        make_chunk(content="c", token_count=4, embedding=None),
    ]
    model = _FakeEmbeddings()

    result = await embed_chunks(model, chunks, max_batch_tokens=8)

    assert model.calls == [["a", "b"], ["c"]]
    assert len(result) == 3
    assert all(chunk.embedding is not None for chunk in result)


async def test_oversized_chunk_is_embedded_alone():
    chunks = [make_chunk(content="large", token_count=100, embedding=None)]
    model = _FakeEmbeddings()

    result = await embed_chunks(model, chunks, max_batch_tokens=8)

    assert model.calls == [["large"]]
    assert result[0].embedding is not None


async def test_rejects_mismatched_vector_count():
    chunks = [
        make_chunk(content="a", token_count=1, embedding=None),
        make_chunk(content="b", token_count=1, embedding=None),
    ]
    model = _FakeEmbeddings(vectors_per_call=1)

    with pytest.raises(RuntimeError, match="returned 1 vectors for 2 chunks"):
        await embed_chunks(model, chunks)


async def test_empty_chunks_do_not_call_the_provider():
    model = _FakeEmbeddings()

    assert await embed_chunks(model, []) == []
    assert model.calls == []


def test_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        list_chunks = [make_chunk()]
        import asyncio

        asyncio.run(embed_chunks(_FakeEmbeddings(), list_chunks, max_batch_tokens=0))
