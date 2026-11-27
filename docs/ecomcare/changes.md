# EcomCare 改造清单

基于 E-commerce-Smart-Agent-main 改造，保留原有业务与前后端结构，新增与修复内容如下。

| 要求 | 本次修改 |
| --- | --- |
| Supervisor + 9专家 | 新增 `app/agents/after_sales.py`，接入主入口与编译器，初始化9个专家配置；售后查询政策走RAG，真实退款申请走订单服务，换货/维修接口缺失时明确转人工 |
| 汇总/质量/决策 | 保留3独立节点；修复并行分支丢失用户上下文、子意图槽位错投、子图输入回写引起重复更新、旧sub_answers重复合并，以及质量返工时提前触发决策的问题 |
| 意图识别 | `app/intent/` 新增9域17组合规范、显式槽位提取；修复订单号规则抢占退款、单意图重复调用、上下文缓存污染、追问续接与切换话题；保留规则+LLM路径 |
| RAG | 保留512/50递归切分、Qwen Dense、FastEmbed BM25、RRF和Qwen重排；增加稳定片段ID/导出清单、实验配置缓存隔离、重排结果校验；Embedding失败不再返回全零向量 |
| 依据与引用 | `PolicyAgent` 对相关性和充分性评审异常保守兜底，拒绝不存在来源、缺引用或检测到幻觉的答案 |
| 会话状态 | 生产主入口使用官方 `AsyncRedisSaver.asetup()`；兼容封装等待权威写入、权威读取，优化JSON副本不替代恢复所需元数据与pending writes；保留差量压缩与安全清理辅助逻辑 |
| 长期记忆 | 修复缓存datetime序列化；Celery提取显式偏好并写入PostgreSQL的UserPreference，处理同用户写锁、幂等和提交后缓存失效；同一个AsyncSession的结构化记忆查询顺序执行 |
| 二级缓存 | 新增 `app/memory/cache.py`，有界L1 LRU/TTL + Redis L2，仅用于记忆查询；默认跨进程最多5秒短暂陈旧 |
| 独立测评 | 新增可执行意图/检索CLI、JDDC导入与来源审计、对话级数据分离、重复/提示词泄漏检查、严格Recall@5与逐条报告；修复上游few-shot评测将holdout放回prompt的问题 |
| 交互与启动 | 客服/后台品牌改为EcomCare；新增Windows启动脚本及独立Worker/Beat的Compose；补齐checkpoint/shadow任务注册，删除不存在的Beat任务与默认自动停Worker调度 |
| 工程验证 | 更新相关AGENTS说明；新增隔离单测入口，修复前端lint问题；提供测试XML、验证报告、锁文件校验和完整源码压缩包 |

## 业务集成

换货、维修等需要外部业务接口或人工处理的操作会转交人工。对已有数据库升级时，在配置中心确认AFTER_SALES路由为 `after_sales`、COMPLAINT路由为 `complaint`。种子脚本保留已有自定义路由。

原始源码归属见 [来源说明](../../SOURCES.md)。
