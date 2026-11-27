# EcomCare · Multi-Agent E-Commerce Customer Service

EcomCare handles consumer product inquiries, order tracking, policy questions, and after-sales support. It combines retrieval-augmented generation (RAG), short- and long-term user memory, and business tools with customer chat, human review, feedback, and response quality evaluation.

## Core Capabilities

- **Multi-agent collaboration:** A LangGraph Supervisor coordinates nine specialist agents through sequential or parallel execution. Three control nodes handle response synthesis, quality evaluation, and subsequent decisions, including completion, re-routing, and human handoff.
- **Hybrid intent recognition:** Business rules and LLM classification cover nine business domains and 17 domain/action combinations, with multi-intent decomposition, slot validation, topic-switch detection, and clarification questions.
- **Hybrid RAG:** Recursive document splitting, Qwen dense embeddings, FastEmbed BM25 sparse retrieval, reciprocal rank fusion (RRF), and Qwen reranking. Relevance, evidence sufficiency, and source citations are checked during response generation.
- **Memory and state:** A Redis Checkpointer persists LangGraph session state. PostgreSQL stores user profiles, preferences, and facts, while Celery extracts and persists memory asynchronously.
- **Two-level memory cache:** A bounded process-local L1 LRU/TTL cache sits above Redis L2, with expiration, capacity eviction, and invalidation after writes. L1 entries in other processes may remain stale for up to five seconds by default.
- **Interaction and evaluation:** FastAPI SSE streaming, React customer and admin interfaces, business tools, human review, user feedback, and dedicated intent/retrieval evaluation CLIs.

The nine specialists are order (`order_agent`), after-sales (`after_sales`), policy (`policy_agent`), logistics (`logistics`), account (`account`), payment (`payment`), product (`product`), shopping cart (`cart`), and complaint (`complaint`).

## Example of running screenshots
<img width="1618" height="990" alt="image" src="https://github.com/user-attachments/assets/fd830028-7d1e-41a1-96fa-3ce272208880" />


## Technology Stack and Structure

Python 3.12/3.13 · FastAPI · LangGraph · Qwen · PostgreSQL · Redis Stack · Qdrant · Celery/RabbitMQ · React/TypeScript/Vite

| Directory | Purpose |
| --- | --- |
| `app/agents/`, `app/graph/` | Specialist agents, Supervisor, and stateful workflows |
| `app/intent/` | Rule/LLM classification, multi-intent processing, slots, and clarification |
| `app/retrieval/`, `data/knowledge/` | Hybrid retrieval, reranking, and knowledge documents |
| `app/memory/`, `app/tasks/` | Short- and long-term memory, caching, and background tasks |
| `frontend/` | Customer chat and admin interfaces |
| `app/evaluation/`, `scripts/`, `tests/` | Evaluation, data ingestion, and automated tests |

See the [architecture guide](docs/ecomcare/architecture.md) for the workflow and the [change log](docs/ecomcare/changes.md) for implementation details.

## Quick Start

Install Docker Desktop or Docker with Compose. Copy `.env.example` to `.env`, then configure your model API keys, database password, and `SECRET_KEY`. `OPENAI_API_KEY` is used for Qwen chat and embeddings through an OpenAI-compatible endpoint; `DASHSCOPE_API_KEY` is used for Qwen reranking. Both can use the same valid Alibaba Cloud Model Studio API key.

On Windows, run in PowerShell:

```powershell
./start-ecomcare.ps1 -SeedDemo -IndexKnowledge
```

Alternatively, use Docker Compose:

```bash
docker compose -f compose.ecomcare.yaml up -d --build
docker compose -f compose.ecomcare.yaml run --rm init python scripts/seed_data.py
docker compose -f compose.ecomcare.yaml run --rm init python scripts/etl_qdrant.py --dir data/knowledge
```

Open the customer interface at `http://localhost:8000/app` and the admin interface at `http://localhost:8000/admin`. Running the seed script explicitly creates the demo accounts `test_user/test123` and `admin/admin123`, intended for local demonstrations only. The BM25 model downloads on first use.

The Compose stack includes PostgreSQL, Redis Stack (JSON/Search), Qdrant, RabbitMQ, FastAPI, and separate Celery Worker and Beat services. Compose configures container service addresses; the host `.env` uses localhost.

For local development, provision the backing services and run:

```bash
uv sync --frozen
uv run uvicorn app.main:app --reload
```

In a separate terminal, start the frontend:

```bash
cd frontend
npm ci
npm run dev
```

On Windows, start a Celery worker with `uv run celery -A app.celery_app worker --pool=solo --loglevel=info`. Run Beat as a separate process.

## Knowledge Ingestion and Evaluation

Place knowledge documents in `data/knowledge/`. Ingestion uses 512-character chunks with a 50-character overlap, upserts them with stable chunk IDs, and exports `data/knowledge_chunks.jsonl` for independent relevance annotation. Use `--recreate` explicitly to rebuild the collection after deleting documents or changing the splitting configuration. Keep knowledge documents separate from prompts and evaluation files.

```bash
# Validate synthetic smoke fixtures: schema, provenance, duplicates, and intent coverage
uv run python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --require-coverage

# Evaluate the rules-only baseline
uv run python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --engine rules --output data/ecomcare/reports/rules_smoke.json

# Run hybrid intent recognition or retrieval against a labelled dataset
uv run python scripts/evaluate_ecomcare.py intent --dataset path/to/intent_holdout.jsonl --engine live --require-coverage
uv run python scripts/evaluate_ecomcare.py retrieval --dataset path/to/retrieval_holdout.jsonl --engine live
```

The [evaluation guide](docs/ecomcare/evaluation.md) describes JSONL schemas, JDDC ingestion, dataset splits, and the Recall@5 definition. Reports record dataset hashes, run configuration, individual predictions, and aggregate metrics.

## Engineering Validation

Selected backend regression tests: **104 passed, with four real-model tests skipped**. The frontend's six tests, lint checks, and production build also passed. Backend checks include module and workflow tests with mocked external services; see the [validation report](docs/ecomcare/validation.md) for exact commands and scope.

```bash
uv run pytest --unit tests/evaluation/test_ecomcare.py -q

# In the frontend directory
cd frontend
npm test
npm run lint
npm run build
```

EcomCare is adapted from the `E-commerce-Smart-Agent-main` codebase and retains the original author metadata. See [source attribution](SOURCES.md).
