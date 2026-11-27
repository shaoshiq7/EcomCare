# EcomCare 本次验证报告

验证日期：2026-11-27（Asia/Shanghai）。环境：Windows、Python 3.12.14，依赖来自 `uv.lock`。

## 后端相关回归

**104 passed，4 skipped，0 failed**，最终运行耗时4.34秒（不含环境准备）。机器可读明细见 [unit-results.xml](unit-results.xml)。4项跳过均需真实LLM/API密钥，不计为通过。

复现命令（PowerShell，在项目根目录）：

```powershell
$cases = @(
 'tests/intent/test_ecomcare_hybrid.py', 'tests/intent/test_ecomcare_sessions.py',
 'tests/graph/test_ecomcare_checkpoint.py', 'tests/graph/test_ecomcare_dispatch.py',
 'tests/graph/test_ecomcare_workflow.py', 'tests/graph/test_ecomcare_memory_session.py',
 'tests/context/test_ecomcare_offline_token_budget.py', 'tests/agents/test_ecomcare_after_sales.py',
 'tests/evaluation/test_ecomcare.py', 'tests/memory/test_two_level_cache.py',
 'tests/memory/test_memory_persistence_contract.py', 'tests/retrieval/test_embeddings.py',
 'tests/retrieval/test_retrieval_contract.py', 'tests/agents/test_policy_grounding.py',
 'tests/test_ecomcare_bootstrap.py', 'tests/test_ecomcare_etl.py',
 'tests/graph/test_checkpointer.py', 'tests/agents/test_policy.py',
 'tests/retrieval/test_reranker.py', 'tests/memory/test_extractor.py'
)
uv run pytest --unit @cases -q --junitxml=docs/ecomcare/unit-results.xml
```

验证内容包括：真实LangGraph编译与执行（外部服务mock），订单/政策并行，订单/售后串行，低质量转人工且决策只执行一次，分支用户与槽位隔离，递归状态差量，权威Checkpoint读取与安全清理边界，追问续接/换话题/上下文缓存，Embedding异常与索引顺序，真实来源引用校验，L1/L2缓存TTL与失效，SQLite中的记忆/偏好写入幂等与用户隔离，以及稳定知识片段ID和评测数据校验。

`--unit` 只用于明确选择且已mock外部I/O的测试；跳过原仓库全局PG建库，并禁用可选tokenizer资产下载。完整数据库/Redis/Qdrant/Celery集成测试与75%覆盖率门禁尚未执行，不能用104项单测替代。SQLite记忆逻辑测试不等于PostgreSQL并发实测。

## 前端

- `npm test`：2个文件，6项测试通过。
- `npm run lint`：通过。
- `npm run build`：TypeScript检查和Vite生产构建通过；可在 `frontend/` 执行 `npm run build` 生成 `dist/`。
- 上游构建插件的esbuild弃用提示与Browserslist数据库更新提示仍存在，不影响本次构建结果。

未运行浏览器登录、真实SSE对话或人工退款审批的端到端测试。

## 静态与启动契约

- 所有本次变更的Python文件经 `ruff format`、`ruff check`：通过。
- `ty check --python <本次Python环境> --error-on-warning app tests`：通过。LangGraph 1.1.6的TypedDict/Callable协议兼容问题使用了局部、有说明的类型抑制。
- 全仓库 `ruff check app tests` 仍有原始 `tests/tasks/test_alert_tasks.py` 中15项 F841/SIM117 问题；该文件与原压缩包SHA256完全相同，未将其算作本次变更通过。
- `uv lock --check --offline`：通过（171个包解析记录）。
- `.env.example` 可被Pydantic Settings解析；修正了原告警邮箱列表格式。
- 新Compose的8个服务及依赖配置通过YAML结构检查；PowerShell启动脚本通过语法解析；Alembic只有一个head `eda726e63e1d`。
- 应用模块导入成功，官方 `AsyncRedisSaver.asetup` 接口存在；所有当前Beat任务均可解析到已注册的Celery任务。

本机未提供Docker运行时和有效模型Key，未实际拉起Compose、执行数据库迁移、下载BM25模型或调用Qwen服务。这里的Compose检查是静态检查，不是容器联调通过。

## 评测数据与本次实测

19条明确标注 `synthetic` 的意图冒烟样例通过9类/17子意图覆盖、去重与提示词精确重合检查。仅规则基线实测 **14/19**（严格用例通过率73.68%，意图集合匹配率78.95%），逐条结果见 `data/ecomcare/reports/rules_smoke.json`。这是规则基线能力检查，不能作为JDDC准确率或规则+LLM混合系统结果。

3条检索示例仅通过标签格式契约检查；其fixture ID不能当真实索引的相关性标签。未运行Dense+BM25/RRF/Qwen在线召回测评。
