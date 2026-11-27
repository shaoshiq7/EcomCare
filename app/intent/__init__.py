"""Provide lazy exports so taxonomy validation needs no service credentials."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.intent.models import (
        ClarificationState,
        IntentAction,
        IntentCategory,
        IntentResult,
        Slot,
        SlotPriority,
    )
    from app.intent.safety import (
        SafetyCheckResult,
        SafetyConfig,
        SafetyFilter,
        SafetyResponseTemplate,
    )
    from app.intent.service import IntentRecognitionService

_EXPORTS = {
    "ClarificationState": "models",
    "IntentAction": "models",
    "IntentCategory": "models",
    "IntentResult": "models",
    "Slot": "models",
    "SlotPriority": "models",
    "SafetyCheckResult": "safety",
    "SafetyConfig": "safety",
    "SafetyFilter": "safety",
    "SafetyResponseTemplate": "safety",
    "IntentRecognitionService": "service",
}
__all__ = [
    "ClarificationState",
    "IntentAction",
    "IntentCategory",
    "IntentResult",
    "Slot",
    "SlotPriority",
    "SafetyCheckResult",
    "SafetyConfig",
    "SafetyFilter",
    "SafetyResponseTemplate",
    "IntentRecognitionService",
]


def __getattr__(name: str):
    """Load service classes only when consumers explicitly request them."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"app.intent.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
