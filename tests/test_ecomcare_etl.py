"""Exercise real chunking with deterministic mocked embedding storage."""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document

from scripts.etl_qdrant import main, process_file


@pytest.mark.asyncio
async def test_etl_stable_ids_preserve_source_and_manifest_across_runs():
    """Reruns cannot change corpus IDs just because file enumeration changes."""
    client = AsyncMock()
    document = Document(page_content="退货政策。" * 180, metadata={"page": 2})
    first, second = [], []

    async def dense(texts):
        return [[1.0, 0.0] for _ in texts]

    async def sparse(embedder, texts):
        return [{"indices": [1], "values": [1.0]} for _ in texts]

    with (
        patch("scripts.etl_qdrant.load_documents", return_value=[document]),
        patch("scripts.etl_qdrant.embed_dense_with_retry", side_effect=dense),
        patch("scripts.etl_qdrant.embed_sparse_with_retry", side_effect=sparse),
    ):
        _, ok = await process_file("unused.md", "policy/returns.md", client, AsyncMock(), 0, first)
        _, ok_again = await process_file(
            "unused.md", "policy/returns.md", client, AsyncMock(), 500, second
        )
    assert ok and ok_again
    assert len(first) > 1
    assert [row["chunk_id"] for row in first] == [row["chunk_id"] for row in second]
    assert all(row["source"] == "policy/returns.md" for row in first)
    assert all(row["meta_data"]["page"] == 3 for row in first)
    assert all(len(row["content"]) <= 512 for row in first)


@pytest.mark.asyncio
async def test_etl_refuses_mixed_prompt_and_evaluation_data_root():
    """Default data root contains few-shots and cannot become knowledge."""
    with pytest.raises(ValueError, match="leak"):
        await main("data")
