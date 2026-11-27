import hashlib
import math
from collections import OrderedDict

import httpx

from app.core.config import settings


class QwenEmbeddings:
    """通义千问 Embedding API 适配器"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int,
        max_cache_entries: int = 1024,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._max_cache_entries = max_cache_entries

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        uncached_texts: list[str] = []
        uncached_indices: list[int] = []

        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                self._cache.move_to_end(key)
                results.append(self._cache[key])
            else:
                results.append([])
                uncached_texts.append(text)
                uncached_indices.append(idx)

        if uncached_texts:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "input": uncached_texts,
                        "dimensions": self.dimensions,
                    },
                    timeout=10.0,
                )
                response.raise_for_status()
                data = response.json()
                items = data.get("data", [])
                if len(items) != len(uncached_texts):
                    raise ValueError("Embedding API returned an unexpected number of vectors")
                if all("index" in item for item in items):
                    if sorted(item["index"] for item in items) != list(range(len(items))):
                        raise ValueError("Embedding API returned invalid vector indices")
                    items = sorted(items, key=lambda item: item["index"])
                embeddings = [item["embedding"] for item in items]
                for vector in embeddings:
                    if (
                        len(vector) != self.dimensions
                        or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in vector)
                        or not any(v != 0 for v in vector)
                    ):
                        raise ValueError("Embedding API returned an invalid dense vector")
                for text, emb, idx in zip(
                    uncached_texts, embeddings, uncached_indices, strict=True
                ):
                    results[idx] = emb
                    if self._max_cache_entries > 0:
                        self._cache[self._cache_key(text)] = emb
                        while len(self._cache) > self._max_cache_entries:
                            self._cache.popitem(last=False)

        return results

    async def aembed_query(self, text: str) -> list[float]:
        results = await self.aembed_documents([text])
        return results[0]


def create_embedding_model() -> QwenEmbeddings:
    return QwenEmbeddings(
        base_url=settings.OPENAI_BASE_URL,
        api_key=settings.OPENAI_API_KEY.get_secret_value(),
        model=settings.EMBEDDING_MODEL,
        dimensions=settings.EMBEDDING_DIM,
    )
