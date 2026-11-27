"""Memory reads sharing an AsyncSession must not execute concurrently."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.graph.nodes import build_memory_node
from app.models.state import make_agent_state


@pytest.mark.asyncio
async def test_memory_node_reads_all_tiers_without_concurrent_session_use(monkeypatch):
    monkeypatch.setattr(
        "tiktoken.get_encoding", lambda name: SimpleNamespace(encode=lambda text: [])
    )
    active = False

    def fetch(value):
        async def read(*args, **kwargs):
            nonlocal active
            if active:
                raise RuntimeError("Concurrent AsyncSession operation")
            active = True
            try:
                await asyncio.sleep(0)
                return value
            finally:
                active = False

        return read

    profile = SimpleNamespace(
        user_id=42,
        membership_level="gold",
        preferred_language="zh",
        timezone="Asia/Shanghai",
        total_orders=2,
        lifetime_value=100,
    )
    manager = MagicMock()
    manager.get_user_profile = AsyncMock(side_effect=fetch(profile))
    manager.get_user_preferences = AsyncMock(
        side_effect=fetch([SimpleNamespace(preference_key="color", preference_value="blue")])
    )
    manager.get_user_facts = AsyncMock(
        side_effect=fetch(
            [SimpleNamespace(fact_type="general", content="prefers shipping", confidence=0.9)]
        )
    )
    manager.get_recent_summaries = AsyncMock(
        side_effect=fetch(
            [SimpleNamespace(summary_text="last turn", resolved_intent="ORDER", created_at=None)]
        )
    )
    node = build_memory_node(manager, MagicMock(), session=MagicMock(), use_supervisor=True)
    command = await node(make_agent_state(question="查询订单", user_id=42, thread_id="u42:s1"))
    assert isinstance(command.update, dict)
    assert {"user_profile", "preferences", "structured_facts", "interaction_summaries"}.issubset(
        command.update["memory_context"]
    )
