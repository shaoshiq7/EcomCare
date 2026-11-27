# EcomCare 流程

```mermaid
flowchart TD
    U[ToC 用户] --> API[FastAPI SSE / 已登录用户]
    API --> R[Router: 安全检查、规则+LLM、多意图、槽位和澄清]
    R -->|缺槽位| C[澄清追问并结束本轮]
    R --> M[加载短期状态与长期记忆]
    M --> S[Supervisor]
    S --> O[订单]
    S --> A[售后]
    S --> P[政策]
    S --> L[物流]
    S --> AC[账户]
    S --> PY[支付]
    S --> PR[商品]
    S --> CA[购物车]
    S --> CO[投诉]
    O & A & P & L & AC & PY & PR & CA & CO --> SY[结果汇总 synthesis]
    SY --> E[质量评估 evaluator]
    E -->|需重新路由| R
    E --> D[后续决策 decider]
    D --> END[回答 / 转人工]
    D --> Q[Celery: 抽取记忆和偏好]
    Q --> PG[(PostgreSQL)]
    PG --> CACHE[L1本地 + L2 Redis]
    CACHE --> M
    CP[(Redis Checkpointer)] -.状态快照.-> M
```

多意图按依赖串行或并行处理，每个专家只接收该子意图、槽位、当前用户与所需上下文。子图只回传专家结果，避免并行重复更新输入。质量节点的Command独立决定返工或进入决策，不通过静态边同时触发两条路径。

政策链路为知识加载 → 512/50递归切分 → Dense/BM25向量 → Qdrant RRF → Qwen重排 → 相关性和充分性评审 → 回答 → 来源/幻觉检查。业务订单和操作结果来自用户隔离的数据库/工具，不以知识检索片段替代真实订单。

实现接口核对：[Redis LangGraph官方说明](https://redis.io/docs/latest/integrate/langgraph/)、[AsyncRedisSaver接口](https://redis-developer.github.io/langgraph-redis/main/api/async_checkpoint_saver.html)、[百炼重排API](https://www.alibabacloud.com/help/en/model-studio/text-rerank-api)。本项目实际验证以 `uv.lock` 的依赖版本与 [validation.md](validation.md) 为准。
