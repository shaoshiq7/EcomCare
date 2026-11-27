"""Run provenance validation and real EcomCare intent/RAG benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.ecomcare import (  # noqa: E402
    evaluate_intents,
    evaluate_retrieval,
    file_sha256,
    read_jsonl,
    validate_cases,
)


def load_prompt_records(directory: Path) -> list[dict[str, Any]]:
    """Load every prompt family so held-out cases cannot leak across roles."""
    records: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*.jsonl")):
        records.extend(read_jsonl(path))
    return records


async def run_intent(records: list[dict[str, Any]], engine: str) -> dict[str, Any]:
    """Use the actual classifier baseline or actual Redis-backed intent service."""
    from app.intent.classifier import IntentClassifier
    from app.intent.multi_intent import MultiIntentProcessor
    from app.intent.slot_validator import SlotValidator

    if engine == "rules":
        if any(case.get("previous_turns") for case in records):
            raise ValueError(
                "The stateless rules baseline cannot evaluate previous_turns; use --engine live"
            )

        class RuleClassifier:
            async def classify(self, query: str, context: dict | None = None):
                return IntentClassifier.classify_rules(query)

        processor = MultiIntentProcessor(classifier=RuleClassifier(), llm=None)
        validator = SlotValidator()

        async def predict_rules(case: dict[str, Any]) -> dict[str, Any]:
            result = await processor.process(case["query"], case.get("history"))
            intents = result.sub_intents
            slots: dict[str, Any] = {}
            for intent in intents:
                slots.update(intent.slots or {})
            return {
                "intents": [
                    {"primary": value.primary_intent.value, "action": value.secondary_intent.value}
                    for value in intents
                ],
                "slots": slots,
                "needs_clarification": any(
                    value.needs_clarification or not validator.validate(value).is_complete
                    for value in intents
                ),
            }

        return await evaluate_intents(records, predict_rules)

    from uuid import uuid4

    import redis.asyncio as redis

    from app.core.config import settings
    from app.core.llm_factory import create_openai_llm
    from app.intent.service import IntentRecognitionService

    client = redis.from_url(settings.REDIS_URL)
    await client.ping()
    service = IntentRecognitionService(llm=create_openai_llm(temperature=0), redis_client=client)
    run_id = uuid4().hex

    async def predict_live(case: dict[str, Any]) -> dict[str, Any]:
        session_id = f"benchmark:{run_id}:{case['id']}"
        for query in case.get("previous_turns", []):
            await service.recognize(query, session_id, case.get("history"))
        result = await service.recognize(case["query"], session_id, case.get("history"))
        intents = [
            {"primary": result.primary_intent.value, "action": result.secondary_intent.value}
        ]
        slots = result.slots or {}
        for pending in slots.get("pending_intents", []):
            intents.append(
                {"primary": pending["primary_intent"], "action": pending["secondary_intent"]}
            )
        return {
            "intents": intents,
            "slots": slots,
            "needs_clarification": result.needs_clarification,
        }

    try:
        report = await evaluate_intents(records, predict_live)
        report["model"] = settings.LLM_MODEL
        report["temperature"] = 0
        return report
    finally:
        keys = [key async for key in client.scan_iter(match=f"intent:session:benchmark:{run_id}:*")]
        if keys:
            await client.delete(*keys)
        await client.aclose()


async def run_retrieval(records: list[dict[str, Any]], id_level: str) -> dict[str, Any]:
    """Call production Dense+BM25/RRF/Qwen reranking with caching disabled."""
    from qdrant_client import models

    from app.core.config import settings
    from app.retrieval.client import QdrantKnowledgeClient
    from app.retrieval.embeddings import create_embedding_model
    from app.retrieval.reranker import QwenReranker
    from app.retrieval.retriever import HybridRetriever
    from app.retrieval.sparse_embedder import SparseTextEmbedder

    client = QdrantKnowledgeClient(
        settings.QDRANT_URL,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        api_key=settings.QDRANT_API_KEY.get_secret_value() or None,
    )
    retriever = HybridRetriever(
        qdrant_client=client,
        dense_embedder=create_embedding_model(),
        sparse_embedder=SparseTextEmbedder(),
        reranker=QwenReranker(
            api_key=settings.DASHSCOPE_API_KEY.get_secret_value(),
            base_url=settings.RERANK_BASE_URL,
            model=settings.RERANK_MODEL,
        ),
        rewriter=None,
        use_multi_query=False,
        cache_manager=None,
    )

    async def predict(query: str) -> list[str]:
        chunks = await retriever.retrieve(query, variant_top_k=5, variant_reranker_enabled=True)
        values: list[str] = []
        for chunk in chunks:
            metadata = chunk.metadata or {}
            value = metadata.get("chunk_id" if id_level == "chunk" else "document_id")
            if not value:
                raise ValueError(
                    f"Retrieved chunk lacks stable {id_level} ID; re-index before evaluation"
                )
            values.append(str(value))
        return values

    try:
        relevant_ids = {value for case in records for value in case["relevant_ids"]}
        if id_level == "chunk":
            found = await client.client.retrieve(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                ids=sorted(relevant_ids),
                with_payload=False,
                with_vectors=False,
            )
            missing = relevant_ids - {str(point.id) for point in found}
        else:
            missing: set[str] = set()
            for document_id in sorted(relevant_ids):
                count = await client.client.count(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    count_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="meta_data.document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    ),
                    exact=True,
                )
                if not count.count:
                    missing.add(document_id)
        if missing:
            raise ValueError(f"Gold relevance IDs are absent from this index: {sorted(missing)}")
        report = await evaluate_retrieval(records, predict, k=5)
        report.update(
            {
                "collection": settings.QDRANT_COLLECTION_NAME,
                "embedding_model": settings.EMBEDDING_MODEL,
                "rerank_model": settings.RERANK_MODEL,
                "id_level": id_level,
            }
        )
        return report
    finally:
        await client.aclose()


def main() -> int:
    """Validate or execute a benchmark; failed dependencies never become scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["intent", "retrieval"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--engine", choices=["validate", "rules", "live"], default="validate")
    parser.add_argument("--prompt-dir", type=Path, default=ROOT / "data/prompt_examples")
    parser.add_argument("--require-coverage", action="store_true")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--id-level", choices=["chunk", "document"], default="chunk")
    parser.add_argument("--corpus-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/ecomcare/reports/latest.json")
    args = parser.parse_args()
    if args.kind == "retrieval" and args.engine == "rules":
        parser.error(
            "Retrieval supports --engine validate or live; no lexical stand-in for hybrid RAG"
        )
    records = read_jsonl(args.dataset)
    validation = validate_cases(
        records,
        kind=args.kind,
        prompt_examples=load_prompt_records(args.prompt_dir),
        require_coverage=args.require_coverage,
        expected_count=args.expected_count,
    )
    report: dict[str, Any] = {
        "project": "EcomCare",
        "kind": args.kind,
        "engine": args.engine,
        "status": "validated_only" if args.engine == "validate" else "measured",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": args.dataset.name,
        "dataset_sha256": file_sha256(args.dataset),
        "validation": validation,
        "limitations": [
            "Synthetic smoke cases are regression fixtures; interpret scores within the recorded dataset and engine scope."
        ],
    }
    if args.corpus_manifest is not None:
        report["corpus_manifest_sha256"] = file_sha256(args.corpus_manifest)
    if args.engine != "validate":
        report["results"] = asyncio.run(
            run_intent(records, args.engine)
            if args.kind == "intent"
            else run_retrieval(records, args.id_level)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "results"},
            ensure_ascii=False,
            indent=2,
        )
    )
    if "results" in report:
        print(
            json.dumps(
                {key: value for key, value in report["results"].items() if key != "details"},
                ensure_ascii=False,
                indent=2,
            )
        )
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
