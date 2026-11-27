"""Verify the ninth specialist delegates real operations with user isolation."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.after_sales import AfterSalesAgent
from app.models.state import make_agent_state


def build_agent(monkeypatch):
    service = MagicMock()
    service.handle_refund_request = AsyncMock(return_value={"response": "已受理"})
    agent = AfterSalesAgent(service, MagicMock())
    monkeypatch.setattr(agent, "_load_config", AsyncMock())
    return agent, service


@pytest.mark.asyncio
async def test_after_sales_refund_uses_current_user_and_structured_order(monkeypatch):
    agent, service = build_agent(monkeypatch)
    result = await agent.process(
        make_agent_state(
            question="SN001",
            user_id=42,
            thread_id="u42:s1",
            intent_result={"primary_intent": "AFTER_SALES", "secondary_intent": "APPLY"},
            slots={"order_sn": "SN001", "action_type": "REFUND"},
        )
    )
    assert result["response"] == "已受理"
    assert service.handle_refund_request.call_args.kwargs["user_id"] == 42
    assert service.handle_refund_request.call_args.kwargs["thread_id"] == "u42:s1"


@pytest.mark.asyncio
async def test_exchange_is_not_misrepresented_as_a_successful_refund(monkeypatch):
    agent, service = build_agent(monkeypatch)
    result = await agent.process(
        make_agent_state(
            question="我要换货SN001",
            slots={"order_sn": "SN001", "action_type": "EXCHANGE"},
        )
    )
    assert result["updated_state"]["needs_human_transfer"] is True
    service.handle_refund_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_after_sales_policy_consult_uses_rag_agent(monkeypatch):
    agent, service = build_agent(monkeypatch)
    agent.policy_agent = MagicMock()
    agent.policy_agent.process = AsyncMock(return_value={"response": "七天[来源:policy]"})
    result = await agent.process(
        make_agent_state(
            question="退货政策",
            intent_result={"secondary_intent": "CONSULT"},
        )
    )
    assert "来源" in result["response"]
    agent.policy_agent.process.assert_awaited_once()
    service.handle_refund_request.assert_not_awaited()
