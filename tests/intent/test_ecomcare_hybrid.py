"""Regression tests for deterministic business rules and slot validation."""

from unittest.mock import MagicMock

from app.intent.classifier import IntentClassifier
from app.intent.models import IntentAction, IntentCategory


def test_order_number_does_not_override_explicit_refund():
    classifier = IntentClassifier(MagicMock())
    result = classifier._classify_with_rules("我想退货，订单SN001")
    assert result.primary_intent == IntentCategory.AFTER_SALES
    assert result.secondary_intent == IntentAction.APPLY
    assert result.slots is not None
    assert result.slots["order_sn"] == "SN001"
    assert result.slots["action_type"] == "REFUND"


def test_explicit_cancel_is_not_generic_order_query():
    result = IntentClassifier(MagicMock())._classify_with_rules("取消订单SN001")
    assert result.primary_intent == IntentCategory.ORDER
    assert result.secondary_intent == IntentAction.CANCEL
