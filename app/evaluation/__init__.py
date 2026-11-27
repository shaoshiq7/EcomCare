"""Expose evaluators lazily so dataset audits require no service configuration."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.evaluation.dataset import (
        GoldenDataset,
        GoldenRecord,
        load_golden_dataset,
        validate_dataset_dimensions,
    )
    from app.evaluation.metrics import (
        answer_correctness,
        containment_rate,
        intent_accuracy,
        rag_precision,
        slot_recall,
        token_efficiency,
        tone_consistency,
    )
    from app.evaluation.pipeline import EvaluationPipeline


def __getattr__(name: str) -> object:
    """Resolve existing public exports only when they are requested."""
    if name in {
        "GoldenDataset",
        "GoldenRecord",
        "load_golden_dataset",
        "validate_dataset_dimensions",
    }:
        module = "app.evaluation.dataset"
    elif name == "EvaluationPipeline":
        module = "app.evaluation.pipeline"
    elif name in __all__:
        module = "app.evaluation.metrics"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


__all__ = [
    "answer_correctness",
    "containment_rate",
    "EvaluationPipeline",
    "GoldenDataset",
    "GoldenRecord",
    "intent_accuracy",
    "load_golden_dataset",
    "rag_precision",
    "slot_recall",
    "tone_consistency",
    "token_efficiency",
    "validate_dataset_dimensions",
]
