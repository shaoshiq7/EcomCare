"""Few-shot intent classification evaluation."""

from __future__ import annotations

import logging
import random
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.evaluation.ecomcare import normalized_query
from app.intent.classifier import IntentClassifier
from app.intent.few_shot_loader import load_intent_examples
from app.intent.models import IntentResult

logger = logging.getLogger(__name__)


def _result_to_dict(result: IntentResult) -> dict[str, Any]:
    return {
        "primary_intent": result.primary_intent.value,
        "secondary_intent": result.secondary_intent.value,
        "tertiary_intent": result.tertiary_intent,
        "confidence": result.confidence,
        "slots": result.slots,
    }


async def evaluate_intent_accuracy(
    llm: BaseChatModel,
    test_examples: list[dict[str, Any]] | None = None,
    use_few_shot: bool = True,
) -> dict[str, Any]:
    """Evaluate intent classification accuracy against a test set.

    If ``test_examples`` is not provided, uses 20%% of the loaded intent examples
    as a hold-out test set.
    """
    supplied_test_set = test_examples is not None
    all_examples = load_intent_examples()
    if not all_examples and test_examples is None:
        return {"accuracy": 0.0, "total": 0, "correct": 0, "use_few_shot": use_few_shot}

    if test_examples is None:
        shuffled = all_examples[:]
        random.Random(42).shuffle(shuffled)
        split_idx = max(1, int(len(shuffled) * 0.8))
        test_examples = shuffled[split_idx:]

    classifier = IntentClassifier(llm)
    held_out_queries = {normalized_query(ex["query"]) for ex in test_examples}
    held_out_sources = {ex["source_id"] for ex in test_examples if ex.get("source_id")}
    held_out_dialogues = {
        ex["source_dialogue_id"] for ex in test_examples if ex.get("source_dialogue_id")
    }
    classifier._few_shot_examples = [
        ex
        for ex in all_examples
        if use_few_shot
        and normalized_query(ex.get("query", "")) not in held_out_queries
        and (not ex.get("source_id") or ex["source_id"] not in held_out_sources)
        and (not ex.get("source_dialogue_id") or ex["source_dialogue_id"] not in held_out_dialogues)
    ]

    correct = 0
    total = len(test_examples)
    errors: list[dict[str, Any]] = []

    for ex in test_examples:
        result = await classifier.classify(ex["query"])
        pred_primary = result.primary_intent.value if result.primary_intent else ""
        ref_primary = ex.get("primary_intent", "")
        if pred_primary == ref_primary:
            correct += 1
        else:
            errors.append(
                {
                    "query": ex["query"],
                    "expected": ref_primary,
                    "predicted": pred_primary,
                    "confidence": result.confidence,
                }
            )

    accuracy = round(correct / total, 4) if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "use_few_shot": use_few_shot,
        "evaluation_scope": "provided_test_set"
        if supplied_test_set
        else "prompt_example_holdout_sanity_check",
        "prompt_examples_after_holdout": len(classifier._few_shot_examples),
        "errors": errors[:10],
    }


async def compare_few_shot_performance(llm: BaseChatModel) -> dict[str, Any]:
    """Compare intent accuracy with and without few-shot examples."""
    all_examples = load_intent_examples()
    shuffled = all_examples[:]
    random.Random(42).shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * 0.8))
    test_examples = shuffled[split_idx:]

    without_fs = await evaluate_intent_accuracy(llm, test_examples, use_few_shot=False)
    with_fs = await evaluate_intent_accuracy(llm, test_examples, use_few_shot=True)

    improvement = round(with_fs["accuracy"] - without_fs["accuracy"], 4)
    return {
        "evaluation_scope": "prompt_example_holdout_sanity_check",
        "without_few_shot": without_fs,
        "with_few_shot": with_fs,
        "improvement": improvement,
        "meets_target": improvement >= 0.03,
    }
