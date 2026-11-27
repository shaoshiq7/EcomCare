# EcomCare 评测与数据规范

评测 CLI 支持 `validate`（契约检查）、`rules`（纯规则基线）和 `live`（真实混合意图或RAG调用）。每次报告记录数据集SHA256、引擎、配置、逐条预测和汇总指标。

## 样例与类别

- `data/ecomcare/intent_smoke.jsonl`：19条标记为 `synthetic` 的人工合成回归样例，覆盖9类业务、17类类别/动作组合、多意图及缺槽位。
- `data/ecomcare/retrieval_contract_examples.jsonl`：3条合成ID契约示例，用于 `validate` 和指标单测。执行在线检索时使用与实际知识索引对应的相关性标签。
- `app/intent/taxonomy.py` 定义业务类别；`OTHER`用于会话兜底，原有`PROMOTION`映射到政策域。

## 意图JSONL

每行包含 `id/query/origin/source_id/expected_intents`。可附加 `expected_slots`、`needs_clarification`、`history` 和 `previous_turns`。

```json
{"id":"case-001","origin":"synthetic","source_id":"reviewed-corpus:001","query":"请查询订单SN9001的状态","expected_intents":[{"primary":"ORDER","action":"QUERY"}],"expected_slots":{"order_sn":"SN9001"},"needs_clarification":false}
```

通过标准为意图/动作集合完全相等、所有标注槽位值相等，且已标注的澄清标志一致。同时报告意图集合准确率、槽位值召回率和逐条错误。

JDDC用例保留 `source_dialogue_id/source_sha256`，设置 `split=test`、`annotation_status=adjudicated`。按照对话划分提示词训练池和测试池，避免同一对话跨集合。校验器检查规范化query、case ID、source ID及对话ID重合；语义近似样例由人工复核。

```bash
python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --require-coverage --engine validate
python scripts/evaluate_ecomcare.py intent --dataset data/ecomcare/intent_smoke.jsonl --engine rules --output data/ecomcare/reports/rules_smoke.json
python scripts/evaluate_ecomcare.py intent --dataset path/to/intent_holdout_v1.jsonl --require-coverage --engine live --output data/ecomcare/reports/intent-live-v1.json
```

`rules`不调用LLM；`live`调用规则+LLM的IntentRecognitionService及Redis会话链路。`previous_turns`由live引擎重放，用于追问和话题切换。

## JDDC导入

导入器支持JSONL或带表头TSV，显式指定用户话语、对话ID和角色字段。按固定随机种子采样，保留文件hash及行号，过滤空行与重复query，输出原始采样、提示词训练池、标注候选及manifest。

```bash
python scripts/prepare_jddc.py path/to/jddc.jsonl --query-field utterance --dialogue-field session_id --role-field speaker --customer-role customer --sample-size 10000 --seed 42 --output-dir data/ecomcare/jddc_raw_v1
```

标注候选经独立人工审核后另存为版本化测试集。`--expected-count`可校验指定版本的样本数量；导入目录和评测文件按版本保存。

## RAG召回评测

每条标签包含 `id/query/origin/source_id/relevant_ids`。`relevant_ids`由独立标注给出，与ETL导出的稳定chunk ID或document ID采用相同粒度。线上引擎禁用检索缓存，执行 Dense+BM25 → RRF → Qwen重排，并预检相关ID是否存在于索引中。

```bash
python scripts/evaluate_ecomcare.py retrieval --dataset data/ecomcare/retrieval_contract_examples.jsonl --engine validate
python scripts/evaluate_ecomcare.py retrieval --dataset path/to/retrieval_holdout_v1.jsonl --engine live --id-level chunk --corpus-manifest data/knowledge_chunks.jsonl --output data/ecomcare/reports/rag-live-v1.json
```

每条 `Recall@5 = |relevant_ids ∩ retrieved_ids[:5]| / |relevant_ids|`，汇总为逐条均值；`Hit@5`表示至少召回一个相关项的查询比例。重复检索ID不增加分数。

## 回答质量与验证

回答质量结合既有correctness、hallucination、tone、containment和线上用户反馈评估。规则基线、检索召回、完整回答质量分别记录引擎与样本范围。

```bash
python -m pytest tests/evaluation/test_ecomcare.py --unit -q
```

评测模块测试覆盖类别、来源、去重、对话划分、提示词重合、槽位值和Recall/Hit差异。
