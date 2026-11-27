# EcomCare · 基于 multi-agent 的电商客服

面向 ToC 商品咨询、订单查询、政策咨询及售后服务，融合 RAG 检索、用户长短期记忆和业务工具调用，提供顾客聊天、人工审核、反馈与回答质量测评。

## 核心能力

- **多 Agent 协作**：LangGraph Supervisor 调度9个业务专家，支持串行与并行执行；通过结果汇总、质量评估、后续决策3个节点完成回答、返工或转人工。
- **混合意图识别**：业务规则结合 LLM，覆盖9类业务意图、17类类别/动作组合，支持多意图拆分、槽位校验、话题切换和澄清追问。
- **RAG 检索**：知识文档递归切分，Qwen Dense + FastEmbed BM25 双路召回、RRF 融合、Qwen Reranker 重排，结合相关性、充分性与来源引用检查生成回答。
- **记忆与状态**：Redis Checkpointer 保存 LangGraph 会话状态；PostgreSQL 保存用户画像、偏好与事实；Celery 异步完成记忆抽取和持久化。
- **二级记忆缓存**：有界 L1 本地 LRU/TTL + L2 Redis，支持过期、容量淘汰和写后失效。默认跨进程 L1 一致性窗口为5秒。
- **交互与测评**：FastAPI SSE、React 顾客端与管理后台，包含业务工具、人工审核、用户反馈及独立意图/检索评测 CLI。

9个专家：订单 `order_agent`、售后 `after_sales`、政策 `policy_agent`、物流 `logistics`、账户 `account`、支付 `payment`、商品 `product`、购物车 `cart`、投诉 `complaint`。

## 技术栈与结构

Python 3.12/3.13 · FastAPI · LangGraph · Qwen · PostgreSQL · Redis Stack · Qdrant · Celery/RabbitMQ · React/TypeScript/Vite。

| 目录 | 用途 |
| --- | --- |
| `app/agents/`、`app/graph/` | 业务专家、Supervisor与状态工作流 |
| `app/intent/` | 规则/LLM分类、多意图、槽位与澄清 |
| `app/retrieval/`、`data/knowledge/` | 混合检索、重排及知识文档 |
| `app/memory/`、`app/tasks/` | 长短期记忆、缓存与异步任务 |
| `frontend/` | 顾客聊天和管理后台 |
| `app/evaluation/`、`scripts/`、`tests/` | 评测、数据导入与自动化测试 |

详细流程见 [架构说明](docs/ecomcare/architecture.md)，工程修改见 [改造清单](docs/ecomcare/changes.md)。

## 快速开始

安装 Docker Desktop / Docker Compose，复制 `.env.example` 为 `.env`，配置模型 Key、数据库密码和 `SECRET_KEY`。`OPENAI_API_KEY` 用于兼容 OpenAI 协议的 Qwen 对话/Embedding，`DASHSCOPE_API_KEY` 用于 Qwen Reranker，可使用同一个有效百炼 Key。

Windows PowerShell：

```powershell
./start-ecomcare.ps1 -SeedDemo -IndexKnowledge
```

通用 Compose 命令：

```bash
docker compose -f compose.ecomcare.yaml up -d --build
docker compose -f compose.ecomcare.yaml run --rm init python scripts/seed_data.py
docker compose -f compose.ecomcare.yaml run --rm init python scripts/etl_qdrant.py --dir data/knowledge
```

访问顾客端 `http://localhost:8000/app`、管理后台 `http://localhost:8000/admin`。显式执行种子脚本后创建演示账号 `test_user/test123` 和 `admin/admin123`，仅用于本地演示。BM25模型首次使用会下载。

Compose 包含 PostgreSQL、Redis Stack（JSON/Search）、Qdrant、RabbitMQ、FastAPI，以及独立的 Celery Worker 和 Beat。容器内服务地址由 Compose 配置，宿主 `.env` 使用 localhost。

本地开发：

```bash
uv sync --frozen
uv run uvicorn app.main:app --reload
# 另一个终端，在frontend目录中执行
npm ci
npm run dev
```

Windows Celery Worker 使用 `uv run celery -A app.celery_app worker --pool=solo --loglevel=info`，Beat 单独运行。

## 知识入库与评测

知识文档放入 `data/knowledge/`。默认按512字符切分、50字符重叠，使用稳定片段ID执行upsert，并导出 `data/knowledge_chunks.jsonl` 供独立标注相关片段。删除文档或调整切分后可显式使用 `--recreate` 重建集合。知识与提示词、评测文件分开存放。

```bash
# 合成冒烟样例的契约、来源、去重和类别覆盖检查
uv run python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --require-coverage
# 纯规则基线
uv run python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --engine rules --output data/ecomcare/reports/rules_smoke.json
# 对指定标注集执行混合意图/检索评测
uv run python scripts/evaluate_ecomcare.py intent --dataset path/to/intent_holdout.jsonl --engine live --require-coverage
uv run python scripts/evaluate_ecomcare.py retrieval --dataset path/to/retrieval_holdout.jsonl --engine live
```

JSONL格式、JDDC导入、数据划分和 Recall@5 定义见 [评测说明](docs/ecomcare/evaluation.md)。报告记录数据集哈希、运行配置、逐条预测及汇总指标。

## 工程验证

相关后端回归：**104项通过、4项真实模型测试跳过**；前端6项测试、lint及生产构建通过。测试包含模拟外部服务的模块与工作流检查，具体命令和范围见 [验证报告](docs/ecomcare/validation.md)。

```bash
uv run pytest --unit tests/evaluation/test_ecomcare.py -q
# frontend目录
npm test
npm run lint
npm run build
```

项目基于 `E-commerce-Smart-Agent-main` 源码改造，保留原始作者元信息；见 [来源说明](SOURCES.md)。
