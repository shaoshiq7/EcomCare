"""Bounded process-local L1 cache over the shared Redis L2 memory cache."""

from __future__ import annotations

import fnmatch
import time
from collections import OrderedDict
from collections.abc import Callable

import redis.asyncio as aioredis

from app.core.cache import CacheManager

_MEMORY_PREFIXES = ("profile:", "facts:", "preferences:", "summaries:", "vsearch:")


class TwoLevelMemoryCache(CacheManager):
    """Cache memory JSON with LRU eviction and a short, monotonic L1 TTL.

    Local writes invalidate L1 immediately. A write in another process removes
    Redis L2 entries; an existing L1 value can survive for at most ``l1_ttl``
    seconds. Redis cache entries retain the configured L2 TTL. This bounded
    eventual consistency is appropriate for preferences, never order mutations.
    """

    def __init__(
        self,
        redis: aioredis.Redis,
        *,
        l1_ttl: float = 5.0,
        l1_max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(redis)
        if l1_ttl < 0 or l1_max_entries < 0:
            raise ValueError("L1 TTL and capacity must be non-negative")
        self._l1_ttl = l1_ttl
        self._l1_max_entries = l1_max_entries
        self._clock = clock
        self._l1: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def _remember(self, key: str, value: str, ttl: float) -> None:
        if (
            not key.startswith(_MEMORY_PREFIXES)
            or not self._l1_max_entries
            or self._l1_ttl <= 0
            or ttl <= 0
        ):
            return
        self._l1[key] = (self._clock() + min(ttl, self._l1_ttl), value)
        self._l1.move_to_end(key)
        while len(self._l1) > self._l1_max_entries:
            self._l1.popitem(last=False)

    async def _redis_get(self, key: str) -> str | None:
        entry = self._l1.get(key)
        if entry is not None:
            expires_at, value = entry
            if self._clock() < expires_at:
                self._l1.move_to_end(key)
                return value
            self._l1.pop(key, None)
        value = await super()._redis_get(key)
        if value is not None:
            self._remember(key, value, self._l1_ttl)
        return value

    async def _redis_set(self, key: str, value: str, ttl: int) -> None:
        await super()._redis_set(key, value, ttl)
        self._remember(key, value, ttl)

    async def _redis_delete(self, key: str) -> None:
        self._l1.pop(key, None)
        await super()._redis_delete(key)

    async def _redis_delete_pattern(self, pattern: str) -> None:
        for key in list(self._l1):
            if fnmatch.fnmatchcase(key, pattern):
                self._l1.pop(key, None)
        await super()._redis_delete_pattern(pattern)
