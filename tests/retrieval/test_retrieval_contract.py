"""Check stable evidence IDs and retrieval configuration isolation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.retrieval.retriever import HybridRetriever


def make_retriever(cache=None):
    """Build a pipeline with mocked model and store boundaries."""
    return HybridRetriever(
        qdrant_client=SimpleNamespace(query_hybrid=AsyncMock(return_value=[])),
        dense_embedder=SimpleNamespace(aembed_query=AsyncMock(return_value=[1.0])),
        sparse_embedder=SimpleNamespace(aembed=AsyncMock(return_value=["sparse"])),
        reranker=SimpleNamespace(rerank=AsyncMock()),
        rewriter=None,
        cache_manager=cache,
    )


def test_retrieval_preserves_point_id_and_document_metadata():
    chunk = HybridRetriever._to_chunk(
        SimpleNamespace(
            id="stable-id",
            payload={
                "content": "policy",
                "source": "returns.md",
                "document_id": "returns",
                "meta_data": {"page": 2},
            },
        ),
        0.95,
    )
    assert chunk.chunk_id == "stable-id"
    assert chunk.metadata == {
        "chunk_id": "stable-id",
        "document_id": "returns",
        "page": 2,
        "score_kind": "reranker",
    }


@pytest.mark.asyncio
async def test_retrieval_cache_separates_top_k_and_reranker_variants():
    cache = SimpleNamespace(get_retrieval=AsyncMock(return_value=None), set_retrieval=AsyncMock())
    retriever = make_retriever(cache)
    await retriever.retrieve("退货政策", variant_top_k=1)
    await retriever.retrieve("退货政策", variant_top_k=5)
    await retriever.retrieve("退货政策", variant_top_k=5, variant_reranker_enabled=False)
    keys = [call.args[0] for call in cache.get_retrieval.await_args_list]
    assert len(set(keys)) == 3


@pytest.mark.asyncio
async def test_retrieval_rejects_unbounded_top_k():
    retriever = make_retriever()
    with pytest.raises(ValueError, match="top_k"):
        await retriever.retrieve("policy", variant_top_k=0)


@pytest.mark.asyncio
async def test_retrieval_dense_failure_is_not_a_fake_empty_result():
    retriever = make_retriever()
    retriever.dense_embedder.aembed_query.side_effect = ConnectionError("model unavailable")
    with pytest.raises(ConnectionError):
        await retriever.retrieve("policy")
    retriever.qdrant_client.query_hybrid.assert_not_awaited()
