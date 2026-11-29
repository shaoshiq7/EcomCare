# EcomCare｜RAG 检索增强

EcomCare 是面向电商咨询与售后场景的多智能体客服项目，围绕商品、订单、物流、支付、账户、购物车、政策和投诉等业务，将意图识别、知识检索、业务工具与人工协作接入同一条服务流程。项目基于现有电商智能体代码扩展，使用 Python、FastAPI、LangGraph、PostgreSQL、Redis 与 React，重点解决“识别用户要办什么、找到回答依据、把业务流程执行完整”三个问题。

EcomCare 的 RAG 链路面向退换货规则、运费说明等政策咨询，将用户问题与知识库中的可引用依据连接起来。入库时加载 Markdown、文本、PDF 和 JSON 文档，采用递归切分，默认每块 512 个字符、重叠 50 个字符，同时保留来源、页码和块位置。文档块生成 Qwen 稠密向量与 BM25 稀疏向量后写入 Qdrant，使语义相近的表述和具体业务关键词都能参与召回。

用户提问后，系统并行生成两类查询向量，由 Qdrant 使用 RRF 融合候选，再通过 Qwen 重排选出更相关的内容。政策专家随后检查文档相关性与证据充分性，基于通过检查的片段生成带来源标记的回答，并继续执行引用核对与生成内容的依据检查。检索无结果、证据不足或检查失败时，返回明确的兜底说明，并建议联系人工客服。

这一设计将知识发现、证据筛选和答案生成分开，便于定位问题发生在召回、排序还是生成阶段。政策知识用于解释规则；真实订单状态和业务操作结果由当前用户对应的数据库与工具提供，避免用政策片段推测订单事实。

## 相关源码与资料

- [知识加载与切分入库](https://github.com/shaoshiq7/EcomCare/blob/main/scripts/etl_qdrant.py)
- [混合检索与重排](https://github.com/shaoshiq7/EcomCare/blob/main/app/retrieval/retriever.py)
- [政策专家与证据检查](https://github.com/shaoshiq7/EcomCare/blob/main/app/agents/policy.py)

[返回文档目录](../README.md)
