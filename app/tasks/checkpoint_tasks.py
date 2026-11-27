"""Celery tasks for checkpoint maintenance."""

import json
import logging
import zlib
from typing import Any

from asgiref.sync import async_to_sync

from app.celery_app import celery_app
from app.core.redis import create_redis_client
from app.graph.checkpointer import OptimizedRedisCheckpoint
from app.observability.metrics import record_checkpoint_cleanup

logger = logging.getLogger(__name__)

_MAX_CHECKPOINTS_PER_THREAD = 100


async def _materialize_retained_boundary(redis_client: Any, index_key: str, cid: str) -> bool:
    """Promote a retained diff into a full snapshot before removing its parents."""
    prefix = "ckpt_opt:" + index_key.removeprefix("ckpt_index:")
    visited: set[str] = set()
    diffs: list[dict[str, Any]] = []
    current_id = cid
    while current_id and current_id not in visited:
        visited.add(current_id)
        raw = await redis_client.get(f"{prefix}:{current_id}")
        if raw is None:
            return False
        try:
            payload = json.loads(zlib.decompress(raw))
        except (zlib.error, json.JSONDecodeError, UnicodeDecodeError):
            return False
        if payload.get("__base__"):
            checkpoint = payload["data"]
            for diff in reversed(diffs):
                checkpoint = OptimizedRedisCheckpoint._apply_diff(checkpoint, diff)
            boundary_key = f"{prefix}:{cid}"
            ttl = await redis_client.ttl(boundary_key)
            full = zlib.compress(json.dumps({"__base__": True, "data": checkpoint}).encode())
            if ttl <= 0:
                return False
            await redis_client.setex(boundary_key, ttl, full)
            return True
        diffs.append(payload.get("diff", {}))
        current_id = payload.get("parent_id", "")
    return False


async def _cleanup_checkpoints_async() -> dict[str, Any]:
    redis_client = create_redis_client()
    try:
        total_removed = 0

        async for key in redis_client.scan_iter(match="ckpt_index:*"):
            key_str = key.decode() if isinstance(key, bytes) else key
            ids = await redis_client.zrange(key_str, 0, -1)
            if len(ids) > _MAX_CHECKPOINTS_PER_THREAD:
                first_retained = ids[-_MAX_CHECKPOINTS_PER_THREAD]
                boundary = (
                    first_retained.decode() if isinstance(first_retained, bytes) else first_retained
                )
                if not await _materialize_retained_boundary(redis_client, key_str, boundary):
                    logger.warning(
                        "Skipping cleanup: retained diff chain could not be materialized"
                    )
                    continue
                to_remove = ids[: len(ids) - _MAX_CHECKPOINTS_PER_THREAD]
                pipe = redis_client.pipeline()
                for cid in to_remove:
                    cid_str = cid.decode() if isinstance(cid, bytes) else cid
                    opt_key = "ckpt_opt:" + key_str.removeprefix("ckpt_index:") + f":{cid_str}"
                    pipe.delete(opt_key)
                pipe.zrem(key_str, *to_remove)
                await pipe.execute()
                total_removed += len(to_remove)
                record_checkpoint_cleanup(len(to_remove))

        return {"status": "success", "removed": total_removed}
    except Exception:
        logger.exception("Checkpoint cleanup failed")
        return {"status": "failed", "removed": 0}
    finally:
        await redis_client.aclose()


@celery_app.task(name="checkpoint.cleanup_old_checkpoints")
def cleanup_old_checkpoints() -> dict[str, Any]:
    return async_to_sync(_cleanup_checkpoints_async)()
