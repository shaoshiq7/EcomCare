"""Test independent benchmark data, metric semantics and source separation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.evaluation.ecomcare import (
    evaluate_intents,
    evaluate_retrieval,
    read_jsonl,
    recall_at_k,
    validate_cases,
)
from scripts.prepare_jddc import import_raw, prepare

ROOT = Path(__file__).resolve().parents[2]


def sample() -> dict:
    """Return a synthetic independently identified case."""
    return {
        "id": "test-1",
        "query": "查订单ABC001的详情",
        "origin": "synthetic",
        "source_id": "test-source-1",
        "expected_intents": [{"primary": "ORDER", "action": "QUERY"}],
    }


def test_ecomcare_smoke_covers_nine_domains_and_seventeen_actions() -> None:
    records = read_jsonl(ROOT / "data/ecomcare/intent_smoke.jsonl")
    result = validate_cases(records, kind="intent", require_coverage=True)
    assert len(result["domain_coverage"]) == 9
    assert len(result["sub_intent_coverage"]) == 17
    assert set(result["origins"]) == {"synthetic"}


def test_ecomcare_duplicate_normalized_query_is_rejected() -> None:
    first = sample()
    duplicate = {
        **first,
        "id": "test-2",
        "source_id": "source-2",
        "query": " 查 订单ＡＢＣ００１的详情 ",
    }
    with pytest.raises(ValueError, match="Duplicate"):
        validate_cases([first, duplicate], kind="intent")


@pytest.mark.parametrize(
    "prompt",
    [
        {"query": "查订单ABC001的详情"},
        {"source_id": "test-source-1"},
        {"source_dialogue_id": "conversation-4"},
    ],
)
def test_ecomcare_query_source_or_dialogue_prompt_leakage_is_rejected(prompt: dict) -> None:
    case = {**sample(), "source_dialogue_id": "conversation-4"}
    with pytest.raises(ValueError, match="leakage|overlaps"):
        validate_cases([case], kind="intent", prompt_examples=[prompt])


def test_ecomcare_jddc_requires_provenance() -> None:
    with pytest.raises(ValueError, match="source_dialogue_id"):
        validate_cases([{**sample(), "origin": "jddc"}], kind="intent")


def test_ecomcare_recall_is_not_hit_rate() -> None:
    assert recall_at_k(["a", "a", "noise"], ["a", "b"]) == 0.5
    assert recall_at_k(["a", "b", "c", "d", "e", "f"], ["f"]) == 0
    with pytest.raises(ValueError):
        recall_at_k([], [])


@pytest.mark.asyncio
async def test_ecomcare_retrieval_reports_macro_recall_and_hit_separately() -> None:
    predictor = AsyncMock(side_effect=[["a"], ["c"]])
    result = await evaluate_retrieval(
        [
            {"id": "a", "query": "one", "relevant_ids": ["a", "b"]},
            {"id": "b", "query": "two", "relevant_ids": ["c"]},
        ],
        predictor,
    )
    assert result["recall_at_5"] == 0.75
    assert result["hit_at_5"] == 1


@pytest.mark.asyncio
async def test_ecomcare_case_pass_requires_slot_values_and_clarification() -> None:
    case = {**sample(), "expected_slots": {"order_sn": "SN123"}, "needs_clarification": False}
    predictor = AsyncMock(
        return_value={
            "intents": case["expected_intents"],
            "slots": {"order_sn": "WRONG"},
            "needs_clarification": False,
        }
    )
    result = await evaluate_intents([case], predictor)
    assert result["intent_set_accuracy"] == 1
    assert result["passed"] == 0
    assert result["slot_value_recall"] == 0


def test_jddc_dialogues_never_cross_prompt_and_test_splits() -> None:
    rows = [{"query": str(i), "source_dialogue_id": f"dialogue-{i // 3}"} for i in range(60)]
    first, audit = prepare(deepcopy(rows), sample_size=60)
    second, _ = prepare(deepcopy(rows), sample_size=60)
    assert first == second
    assert audit["dialogue_overlap"] == 0
    train_ids = {row["source_dialogue_id"] for row in first if row["split"] == "prompt_train"}
    test_ids = {row["source_dialogue_id"] for row in first if row["split"] == "test"}
    assert not train_ids & test_ids
    with pytest.raises(ValueError, match="10000"):
        prepare(rows)


def test_jddc_import_deduplicates_and_preserves_source_hash(tmp_path: Path) -> None:
    source = tmp_path / "raw.jsonl"
    source.write_text(
        '{"query":"你好ＡＢＣ", "dialogue_id":"d1", "role":"customer"}\n'
        '{"query":"你好abc", "dialogue_id":"d2", "role":"customer"}\n'
        '{"query":"客服回答", "dialogue_id":"d1", "role":"agent"}\n',
        encoding="utf-8",
    )
    rows, audit = import_raw(
        source,
        file_format="jsonl",
        query_field="query",
        dialogue_field="dialogue_id",
        role_field="role",
        customer_role="customer",
    )
    assert len(rows) == 1
    assert len(rows[0]["source_sha256"]) == 64
    assert audit["duplicate_queries"] == 1
    assert audit["filtered_roles"] == 1


@pytest.mark.asyncio
async def test_few_shot_evaluation_excludes_held_out_queries_from_prompts() -> None:
    from app.evaluation.few_shot_eval import evaluate_intent_accuracy
    from app.intent.models import IntentAction, IntentCategory, IntentResult

    held_out = {"query": "独立测试查询ABC", "primary_intent": "ORDER"}
    training = {"query": "开发样例XYZ", "primary_intent": "ORDER"}
    classifier = MagicMock()
    classifier._few_shot_examples = [held_out, training]
    classifier.classify = AsyncMock(
        return_value=IntentResult(
            primary_intent=IntentCategory.ORDER,
            secondary_intent=IntentAction.QUERY,
        )
    )
    with (
        patch(
            "app.evaluation.few_shot_eval.load_intent_examples", return_value=[held_out, training]
        ),
        patch("app.evaluation.few_shot_eval.IntentClassifier", return_value=classifier),
    ):
        await evaluate_intent_accuracy(MagicMock(), [held_out], use_few_shot=True)
    assert held_out not in classifier._few_shot_examples
    assert training in classifier._few_shot_examples
