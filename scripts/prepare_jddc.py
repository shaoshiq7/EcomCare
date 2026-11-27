"""Import an explicitly mapped JDDC sample with provenance and dialogue splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.ecomcare import file_sha256, normalized_query  # noqa: E402


def import_raw(
    source: Path,
    *,
    file_format: str,
    query_field: str,
    dialogue_field: str,
    role_field: str | None = None,
    customer_role: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read a mapped JSONL/TSV export; never guess customer/agent columns."""
    source_hash = file_sha256(source)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts = {"source_rows": 0, "filtered_roles": 0, "empty_rows": 0, "duplicate_queries": 0}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        if file_format == "jsonl":
            rows = (
                (number, json.loads(line)) for number, line in enumerate(stream, 1) if line.strip()
            )
        else:
            rows = enumerate(csv.DictReader(stream, delimiter="\t"), 2)
        for line_number, row in rows:
            counts["source_rows"] += 1
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number}: expected a JSON object")
            if role_field is not None and str(row.get(role_field)) != customer_role:
                counts["filtered_roles"] += 1
                continue
            if query_field not in row or dialogue_field not in row:
                raise ValueError(f"Line {line_number}: missing mapped query/dialogue columns")
            query_value, dialogue_value = row[query_field], row[dialogue_field]
            if not isinstance(query_value, str) or dialogue_value is None:
                counts["empty_rows"] += 1
                continue
            query, dialogue = query_value.strip(), str(dialogue_value).strip()
            if not query or not dialogue:
                counts["empty_rows"] += 1
                continue
            normalized = normalized_query(query)
            if normalized in seen:
                counts["duplicate_queries"] += 1
                continue
            seen.add(normalized)
            query_hash = hashlib.sha256(normalized.encode()).hexdigest()
            records.append(
                {
                    "id": f"jddc-{query_hash[:20]}",
                    "query": query,
                    "origin": "jddc",
                    "source_id": f"{source_hash}:{line_number}",
                    "source_dialogue_id": dialogue,
                    "source_line": line_number,
                    "source_sha256": source_hash,
                }
            )
    return records, counts


def prepare(
    records: list[dict[str, Any]],
    *,
    sample_size: int = 10000,
    seed: int = 42,
    test_fraction: float = 0.2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample utterances and allocate whole dialogues to disjoint splits."""
    if sample_size < 1 or len(records) < sample_size:
        raise ValueError(f"Need {sample_size} unique customer utterances; available {len(records)}")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    sampled = random.Random(seed).sample(records, sample_size)
    for row in sampled:
        split_hash = hashlib.sha256(f"{seed}:{row['source_dialogue_id']}".encode()).hexdigest()
        value = int(split_hash[:16], 16) / 2**64
        row["split"] = "test" if value < test_fraction else "prompt_train"
    test_dialogues = {row["source_dialogue_id"] for row in sampled if row["split"] == "test"}
    prompt_dialogues = {
        row["source_dialogue_id"] for row in sampled if row["split"] == "prompt_train"
    }
    assert not (test_dialogues & prompt_dialogues)
    return sampled, {
        "seed": seed,
        "sample_size": sample_size,
        "unique_dialogues": len(test_dialogues | prompt_dialogues),
        "test_dialogues": len(test_dialogues),
        "prompt_train_dialogues": len(prompt_dialogues),
        "test_rows": sum(row["split"] == "test" for row in sampled),
        "prompt_train_rows": sum(row["split"] == "prompt_train" for row in sampled),
        "dialogue_overlap": 0,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a UTF-8 JSONL artifact."""
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def main() -> int:
    """Prepare a raw audit and unlabelled candidates, without inventing labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--format", choices=["jsonl", "tsv"], default="jsonl")
    parser.add_argument("--query-field", default="query")
    parser.add_argument("--dialogue-field", default="dialogue_id")
    parser.add_argument("--role-field")
    parser.add_argument("--customer-role")
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/ecomcare/jddc")
    args = parser.parse_args()
    if bool(args.role_field) != bool(args.customer_role):
        parser.error("--role-field and --customer-role must be provided together")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty; datasets are versioned and immutable")
    records, counts = import_raw(
        args.source,
        file_format=args.format,
        query_field=args.query_field,
        dialogue_field=args.dialogue_field,
        role_field=args.role_field,
        customer_role=args.customer_role,
    )
    sampled, audit = prepare(records, sample_size=args.sample_size, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "raw_sample.jsonl", sampled)
    candidates = [
        {**row, "expected_intents": [], "expected_slots": {}, "annotation_status": "unlabelled"}
        for row in sampled
        if row["split"] == "test"
    ]
    write_jsonl(args.output_dir / "annotation_candidates.jsonl", candidates)
    write_jsonl(
        args.output_dir / "prompt_train_pool.jsonl",
        [row for row in sampled if row["split"] == "prompt_train"],
    )
    manifest = {
        "source_file": args.source.name,
        "source_sha256": file_sha256(args.source),
        "mapping": {
            "format": args.format,
            "query_field": args.query_field,
            "dialogue_field": args.dialogue_field,
            "role_field": args.role_field,
            "customer_role": args.customer_role,
        },
        "counts": counts,
        "audit": audit,
        "status": "raw_sample_only_requires_independent_human_annotation",
        "independent_test_cases": 0,
        "notes": "Obtain JDDC under its applicable terms. Preserve source and dialogue IDs during annotation. The manifest records raw import and annotation workflow metadata.",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
