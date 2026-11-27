"""Exercise L1/L2 fallback, tenant keys, expiry and invalidation without Redis."""

from unittest.mock import AsyncMock

import pytest

from app.memory.cache import TwoLevelMemoryCache


def make_cache(ttl: float = 5.0, capacity: int = 2):
    """Build an isolated cache with deterministic monotonic time."""
    redis = AsyncMock()
    redis.get.return_value = '[{"preference_key":"color","preference_value":"blue"}]'
    now = [0.0]
    cache = TwoLevelMemoryCache(redis, l1_ttl=ttl, l1_max_entries=capacity, clock=lambda: now[0])
    return cache, redis, now


@pytest.mark.asyncio
async def test_memory_l1_hit_avoids_redis_and_expiry_reads_l2():
    cache, redis, now = make_cache()
    assert (await cache.get_preferences(1))[0]["preference_value"] == "blue"
    await cache.get_preferences(1)
    assert redis.get.await_count == 1
    now[0] = 5.0
    redis.get.return_value = "[]"
    assert await cache.get_preferences(1) == []
    assert redis.get.await_count == 2


@pytest.mark.asyncio
async def test_memory_l1_is_bounded_and_separates_users():
    cache, redis, _ = make_cache(capacity=1)
    await cache.get_preferences(1)
    await cache.get_preferences(2)
    await cache.get_preferences(1)
    assert redis.get.await_count == 3
    assert len(cache._l1) == 1


@pytest.mark.asyncio
async def test_memory_write_and_invalidate_update_both_levels():
    cache, redis, _ = make_cache()
    await cache.set_preferences(1, [{"preference_value": "red"}])
    assert await cache.get_preferences(1) == [{"preference_value": "red"}]
    redis.get.assert_not_awaited()
    await cache.invalidate_preferences(1)
    redis.delete.assert_awaited_once_with("preferences:1")
    redis.get.return_value = None
    assert await cache.get_preferences(1) is None


@pytest.mark.asyncio
async def test_memory_pattern_invalidation_does_not_clear_another_user():
    cache, redis, _ = make_cache()
    redis.scan_iter = lambda **kwargs: empty_keys()
    await cache.set_facts(1, [{"content": "blue"}])
    await cache.set_facts(2, [{"content": "red"}])
    await cache.invalidate_facts(1)
    redis.get.return_value = None
    assert await cache.get_facts(1) is None
    assert await cache.get_facts(2) == [{"content": "red"}]


async def empty_keys():
    """Yield no keys for an isolated Redis scan."""
    for key in ():
        yield key


@pytest.mark.asyncio
async def test_memory_l1_does_not_cache_intent_or_rag_entries():
    cache, redis, _ = make_cache()
    redis.get.return_value = "[]"
    await cache.get_retrieval("policy")
    await cache.get_retrieval("policy")
    assert redis.get.await_count == 2
    assert not cache._l1
