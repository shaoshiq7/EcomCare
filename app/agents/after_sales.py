"""Handle after-sales requests through authenticated business services."""

from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.base import BaseAgent
from app.intent.rule_slots import extract_explicit_slots
from app.models.state import AgentProcessResult, AgentState
from app.services.order_service import OrderService

AFTER_SALES_SYSTEM_PROMPT = """你是 EcomCare 售后专家。
依据当前用户的真实订单及售后政策处理申请，先校验资格再提交退款。
不可编造退款、换货或维修的执行结果；没有业务接口时转人工处理。
"""


class AfterSalesAgent(BaseAgent):
    """Separate after-sales execution from order information queries."""

    def __init__(
        self,
        order_service: OrderService,
        llm: BaseChatModel,
        policy_agent: BaseAgent | None = None,
    ) -> None:
        super().__init__("after_sales", llm=llm, system_prompt=AFTER_SALES_SYSTEM_PROMPT)
        self.order_service = order_service
        self.policy_agent = policy_agent

    async def process(self, state: AgentState) -> AgentProcessResult:
        """Consult policy or execute a validated refund for the current user."""
        await self._load_config()
        user_id = state.get("user_id")
        if user_id is None:
            return {"response": "请先登录后办理售后。"}
        intent = state.get("intent_result") or {}
        question = state.get("question", "")
        if intent.get("secondary_intent") == "CONSULT":
            if self.policy_agent is not None:
                return await self.policy_agent.process(state)
            return {
                "response": "请提供具体售后问题，我将为您转接人工核对政策。",
                "updated_state": {
                    "needs_human_transfer": True,
                    "transfer_reason": "after_sales_policy_unavailable",
                },
            }
        slots = {**extract_explicit_slots(question), **(state.get("slots") or {})}
        order_sn = slots.get("order_sn")
        if not order_sn:
            return {
                "response": "请提供需要办理售后的订单号。",
                "updated_state": {"awaiting_clarification": True},
            }
        action = slots.get("action_type")
        if action in {"EXCHANGE", "REPAIR"}:
            return {
                "response": "已记录您的换货或维修需求，需要人工客服核对商品与服务范围。",
                "updated_state": {
                    "needs_human_transfer": True,
                    "transfer_reason": "after_sales_manual_operation",
                },
            }
        if action != "REFUND":
            return {
                "response": "请确认需要退货退款、换货还是维修。",
                "updated_state": {"awaiting_clarification": True},
            }
        return await self.order_service.handle_refund_request(
            question=f"{question}\n订单号：{order_sn}",
            user_id=user_id,
            thread_id=state.get("thread_id", ""),
        )
