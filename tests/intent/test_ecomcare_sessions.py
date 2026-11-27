"""Exercise conversational intent recognition without infrastructure."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.intent.models import IntentCategory
from app.intent.safety import SafetyCheckResult
from app.intent.service import IntentRecognitionService


class MemoryRedis:
    """Store serialized session values for isolated conversation tests."""

    def __init__(self):
        self.values = {}

    async def get(self, key):
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        self.values[key] = value


def build_service():
    cache = MagicMock()
    cache.get_intent = AsyncMock(return_value=None)
    cache.set_intent = AsyncMock()
    data = MemoryRedis()
    redis_client = MagicMock()
    redis_client.get = AsyncMock(side_effect=data.get)
    redis_client.setex = AsyncMock(side_effect=data.setex)
    service = IntentRecognitionService(MagicMock(), redis_client, cache_manager=cache)
    safety_filter = MagicMock()
    safety_filter.check = AsyncMock(
        return_value=SafetyCheckResult(
            is_safe=True, risk_level="low", risk_type=None, reason="safe"
        )
    )
    service.safety_filter = safety_filter
    return service


@pytest.mark.asyncio
async def test_refund_slot_reply_keeps_after_sales_intent_and_collected_action():
    service = build_service()
    first = await service.recognize("我要退货", "u1:s1")
    assert first.primary_intent == IntentCategory.AFTER_SALES
    assert first.missing_slots == ["order_sn"]
    prompt = await service.clarify("u1:s1", "我要退货")
    assert "订单号" in prompt.response
    resumed = await service.recognize("SN001", "u1:s1")
    assert resumed.primary_intent == IntentCategory.AFTER_SALES
    assert resumed.slots["order_sn"] == "SN001"
    assert resumed.slots["action_type"] == "REFUND"
    assert resumed.needs_clarification is False


@pytest.mark.asyncio
async def test_new_topic_does_not_fill_previous_required_slot():
    service = build_service()
    await service.recognize("我要退货", "u1:s1")
    await service.clarify("u1:s1", "我要退货")
    result = await service.recognize("换个话题，我的购物车有什么", "u1:s1")
    assert result.primary_intent == IntentCategory.CART
    assert "order_sn" not in result.slots


@pytest.mark.asyncio
async def test_contextual_cache_keys_isolate_users_and_history():
    service = build_service()
    await service.recognize("我的订单", "u1:s1")
    await service.recognize("我的订单", "u2:s1")
    keys = [call.args[0] for call in service._cache.get_intent.call_args_list]
    assert len(keys) == 2
    assert keys[0] != keys[1]
    assert "u1:s1" in keys[0]
    assert "u2:s1" in keys[1]


@pytest.mark.asyncio
async def test_single_intent_is_classified_once():
    service = build_service()
    service.classifier.classify = AsyncMock(wraps=service.classifier.classify)
    await service.recognize("我的订单", "u1:s1")
    service.classifier.classify.assert_awaited_once()
