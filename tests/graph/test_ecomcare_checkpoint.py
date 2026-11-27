"""Guard recursive state reconstruction and retained checkpoint dependencies."""

import json
import zlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.graph.checkpointer import OptimizedRedisCheckpoint
from app.tasks.checkpoint_tasks import _materialize_retained_boundary


def test_nested_checkpoint_diff_preserves_unchanged_state_channels():
    old = {"channel_values": {"user_id": 42, "answer": "old", "slots": {"a": 1, "b": 2}}}
    new = {"channel_values": {"user_id": 42, "answer": "new", "slots": {"b": 2}}}
    diff = OptimizedRedisCheckpoint._compute_diff(old, new)
    assert OptimizedRedisCheckpoint._apply_diff(old, diff) == new


@pytest.mark.asyncio
async def test_cleanup_promotes_boundary_before_parent_deletion():
    redis = MagicMock()
    records = {
        "ckpt_opt:user:42:session::c1": {"__base__": True, "data": {"id": "c1", "x": 1, "y": 2}},
        "ckpt_opt:user:42:session::c2": {
            "__base__": False,
            "parent_id": "c1",
            "diff": {"id": "c2", "x": 3},
        },
    }
    redis.get = AsyncMock(side_effect=lambda key: zlib.compress(json.dumps(records[key]).encode()))
    redis.ttl = AsyncMock(return_value=120)
    redis.setex = AsyncMock()
    assert await _materialize_retained_boundary(redis, "ckpt_index:user:42:session:", "c2")
    stored = json.loads(zlib.decompress(redis.setex.call_args.args[2]))
    assert stored == {"__base__": True, "data": {"id": "c2", "x": 3, "y": 2}}


@pytest.mark.asyncio
async def test_optimized_copy_cannot_replace_missing_authoritative_metadata():
    redis = MagicMock()
    redis.get = AsyncMock(
        return_value=zlib.compress(
            json.dumps({"__base__": True, "data": {"id": "c1", "channel_values": {}}}).encode()
        )
    )
    saver = OptimizedRedisCheckpoint(redis)
    saver._base_saver = AsyncMock()
    saver._base_saver.aget_tuple.return_value = None
    assert (
        await saver.aget_tuple(
            {"configurable": {"thread_id": "t1", "checkpoint_ns": "", "checkpoint_id": "c1"}}
        )
        is None
    )
