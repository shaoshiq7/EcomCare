"""Independent EcomCare benchmark contracts, provenance checks and metrics."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Protocol


def normalized_query(query: str) -> str:
    """Normalize Unicode, case and whitespace for exact leakage checks."""
    return "".join(unicodedata.normalize("NFKC", query).casefold().split())


def file_sha256(path: Path) -> str:
    """Hash a dataset or source file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read an immutable nonempty JSONL dataset and reject malformed rows."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            records.append(row)
    if not records:
        raise ValueError(f"Empty dataset: {path}")
    return records


def _text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{row.get('id', '<unknown>')}: missing nonempty {key}")
    return value


def validate_cases(
    records: list[dict[str, Any]],
    *,
    kind: str,
    prompt_examples: list[dict[str, Any]] | None = None,
    require_coverage: bool = False,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Reject duplicates and prompt leakage, then report business coverage.

    The check catches exact normalized queries, source utterance IDs and source
    dialogue IDs. Semantic paraphrase leakage still requires human review.
    """
    from app.intent.taxonomy import BUSINESS_TAXONOMY

    if not records:
        raise ValueError("An evaluation dataset must contain at least one case")
    if kind not in {"intent", "retrieval"}:
        raise ValueError(f"Unknown evaluation kind: {kind}")
    if expected_count is not None and len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} cases, received {len(records)}")
    prompts = prompt_examples or []
    prompt_queries = {normalized_query(str(row.get("query", ""))) for row in prompts}
    prompt_sources = {row["source_id"] for row in prompts if row.get("source_id")}
    prompt_dialogues = {
        row["source_dialogue_id"] for row in prompts if row.get("source_dialogue_id")
    }
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    seen_sources: set[str] = set()
    coverage: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    origins: Counter[str] = Counter()
    for row in records:
        case_id = _text(row, "id")
        query = _text(row, "query")
        origin = _text(row, "origin")
        source_id = _text(row, "source_id")
        normalized = normalized_query(query)
        if case_id in seen_ids or normalized in seen_queries or source_id in seen_sources:
            raise ValueError(f"Duplicate case ID, normalized query or source ID: {case_id}")
        if normalized in prompt_queries or source_id in prompt_sources:
            raise ValueError(f"Prompt/training leakage in case: {case_id}")
        dialogue = row.get("source_dialogue_id")
        if dialogue and dialogue in prompt_dialogues:
            raise ValueError(f"Dialogue overlaps prompt/training split: {case_id}")
        if origin == "jddc":
            if not dialogue or not row.get("source_sha256"):
                raise ValueError(f"JDDC case needs source_dialogue_id and source_sha256: {case_id}")
            if row.get("split") != "test" or row.get("annotation_status") != "adjudicated":
                raise ValueError(
                    f"JDDC evaluation requires split=test and annotation_status=adjudicated: {case_id}"
                )
        if not isinstance(row.get("history", []), list):
            raise ValueError(f"history must be an array: {case_id}")
        if not isinstance(row.get("previous_turns", []), list) or not all(
            isinstance(turn, str) for turn in row.get("previous_turns", [])
        ):
            raise ValueError(f"previous_turns must contain query strings: {case_id}")
        seen_ids.add(case_id)
        seen_queries.add(normalized)
        seen_sources.add(source_id)
        origins[origin] += 1
        if kind == "retrieval":
            relevant = row.get("relevant_ids")
            if (
                not isinstance(relevant, list)
                or not relevant
                or not all(isinstance(value, str) and value for value in relevant)
            ):
                raise ValueError(f"relevant_ids must contain stable corpus IDs: {case_id}")
            if len(relevant) != len(set(relevant)):
                raise ValueError(f"Duplicate relevant IDs: {case_id}")
            continue
        labels = row.get("expected_intents")
        if not isinstance(labels, list) or not labels:
            raise ValueError(f"expected_intents needs adjudicated labels: {case_id}")
        label_keys: set[tuple[str, str]] = set()
        for label in labels:
            if not isinstance(label, dict):
                raise ValueError(f"Intent label must be an object: {case_id}")
            primary, action = label.get("primary"), label.get("action")
            if primary not in BUSINESS_TAXONOMY or action not in BUSINESS_TAXONOMY[primary]:
                raise ValueError(f"Unknown 9-domain/17-action label: {primary}/{action}")
            label_key = (primary, action)
            if label_key in label_keys:
                raise ValueError(f"Duplicate intent label: {case_id}")
            label_keys.add(label_key)
            coverage[f"{primary}/{action}"] += 1
            domains[primary] += 1
        if not isinstance(row.get("expected_slots", {}), dict):
            raise ValueError(f"expected_slots must be an object: {case_id}")
        if "needs_clarification" in row and not isinstance(row["needs_clarification"], bool):
            raise ValueError(f"needs_clarification must be boolean: {case_id}")
    required = {
        f"{domain}/{action}" for domain, actions in BUSINESS_TAXONOMY.items() for action in actions
    }
    missing = sorted(required - coverage.keys()) if kind == "intent" else []
    if require_coverage and missing:
        raise ValueError(f"Missing business intent/action coverage: {', '.join(missing)}")
    return {
        "total": len(records),
        "origins": dict(origins),
        "domain_coverage": dict(sorted(domains.items())),
        "sub_intent_coverage": dict(sorted(coverage.items())),
        "missing_sub_intents": missing,
        "duplicate_check": "passed",
        "prompt_overlap_check": "passed",
        "leakage_limit": "Exact normalized query, source ID and dialogue ID only; human review still required.",
    }


def recall_at_k(retrieved: list[str], relevant: list[str], k: int = 5) -> float:
    """Compute set recall at k; duplicate retrieved IDs cannot inflate recall."""
    if k < 1 or not relevant:
        raise ValueError("k must be positive and relevant IDs must be nonempty")
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


class IntentPredictor(Protocol):
    """Protocol for a live service or an explicitly named offline baseline."""

    async def __call__(self, case: dict[str, Any]) -> dict[str, Any]: ...


async def evaluate_intents(
    records: list[dict[str, Any]], predictor: IntentPredictor
) -> dict[str, Any]:
    """Score intent sets, slot values and clarification without hiding errors."""
    if not records:
        raise ValueError("Cannot score an empty intent benchmark")
    details: list[dict[str, Any]] = []
    slot_total = slot_correct = label_correct = strict_correct = 0
    for case in records:
        predicted = await predictor(case)
        expected = {(label["primary"], label["action"]) for label in case["expected_intents"]}
        actual = {(label["primary"], label["action"]) for label in predicted["intents"]}
        intents_match = actual == expected
        slots = predicted.get("slots") or {}
        expected_slots = case.get("expected_slots", {})
        slot_matches = {key: slots.get(key) == value for key, value in expected_slots.items()}
        slot_total += len(slot_matches)
        slot_correct += sum(slot_matches.values())
        clarification_match = (
            "needs_clarification" not in case
            or predicted.get("needs_clarification") == case["needs_clarification"]
        )
        passed = intents_match and all(slot_matches.values()) and clarification_match
        label_correct += intents_match
        strict_correct += passed
        details.append(
            {
                "id": case["id"],
                "expected": sorted([list(label) for label in expected]),
                "predicted": sorted([list(label) for label in actual]),
                "intent_set_match": intents_match,
                "slot_value_matches": slot_matches,
                "clarification_match": clarification_match,
                "passed": passed,
            }
        )
    return {
        "total": len(records),
        "passed": strict_correct,
        "strict_case_accuracy": strict_correct / len(records),
        "intent_set_accuracy": label_correct / len(records),
        "slot_value_recall": slot_correct / slot_total if slot_total else None,
        "definition": "A case passes only when the intent/action set, labelled slot values and optional clarification flag all match.",
        "details": details,
    }


class RetrievalPredictor(Protocol):
    """Return ordered stable chunk or document IDs from a real retriever."""

    async def __call__(self, query: str) -> list[str]: ...


async def evaluate_retrieval(
    records: list[dict[str, Any]], predictor: RetrievalPredictor, k: int = 5
) -> dict[str, Any]:
    """Report macro Recall@k separately from per-query hit rate."""
    if not records:
        raise ValueError("Cannot score an empty retrieval benchmark")
    details: list[dict[str, Any]] = []
    for case in records:
        retrieved = await predictor(case["query"])
        recall = recall_at_k(retrieved, case["relevant_ids"], k)
        details.append(
            {
                "id": case["id"],
                "retrieved_ids": retrieved[:k],
                "relevant_ids": case["relevant_ids"],
                "recall": recall,
                "hit": recall > 0,
            }
        )
    return {
        "total": len(records),
        "k": k,
        f"recall_at_{k}": sum(row["recall"] for row in details) / len(details),
        f"hit_at_{k}": sum(row["hit"] for row in details) / len(details),
        "definition": "Macro mean of |relevant IDs intersect first k retrieved IDs| / |relevant IDs|. Hit@k is reported separately.",
        "details": details,
    }
