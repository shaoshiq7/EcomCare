"""Validate embedding API failures and vector shape before any indexing."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.retrieval.embeddings import QwenEmbeddings


def mock_client(data=None, error=None):
    """Create an async HTTP client with a synchronous response object."""
    response = MagicMock()
    response.json.return_value = data
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.return_value = response
    client.post.side_effect = error
    return client


@pytest.mark.asyncio
async def test_embeddings_http_failure_propagates_instead_of_zero_vectors():
    model = QwenEmbeddings("https://example.test/v1", "test", "embed", 2)
    client = mock_client(error=httpx.ConnectError("offline"))
    with (
        patch("app.retrieval.embeddings.httpx.AsyncClient", return_value=client),
        pytest.raises(httpx.ConnectError),
    ):
        await model.aembed_query("退货")
    assert not model._cache


@pytest.mark.asyncio
@pytest.mark.parametrize("vector", [[0.0, 0.0], [0.1], [float("nan"), 1.0]])
async def test_embeddings_invalid_vector_is_rejected(vector):
    model = QwenEmbeddings("https://example.test/v1", "test", "embed", 2)
    client = mock_client({"data": [{"index": 0, "embedding": vector}]})
    with (
        patch("app.retrieval.embeddings.httpx.AsyncClient", return_value=client),
        pytest.raises(ValueError, match="invalid dense vector"),
    ):
        await model.aembed_query("退货")


@pytest.mark.asyncio
async def test_embeddings_orders_api_indices_and_uses_bounded_cache():
    model = QwenEmbeddings("https://example.test/v1", "test", "embed", 2, max_cache_entries=1)
    client = mock_client(
        {
            "data": [
                {"index": 1, "embedding": [0.3, 0.4]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        }
    )
    with patch("app.retrieval.embeddings.httpx.AsyncClient", return_value=client):
        vectors = await model.aembed_documents(["first", "second"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert len(model._cache) == 1
