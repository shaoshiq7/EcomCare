"""Run the complete LangGraph with mocked business services and model calls."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from app.agents.base import BaseAgent
from app.agents.supervisor import SupervisorAgent
from app.graph.workflow import create_workflow
from app.models.state import make_agent_state


class RecordingExpert(BaseAgent):
    """Record the authenticated business inputs received at the graph boundary."""

    def __init__(self, name, result=None):
        super().__init__(name, MagicMock())
        self.received = []
        self.result = result

    async def process(self, state):
        self.received.append(state)
        if self.name == "router" and state.get("retry_requested"):
            return {
                "response": "已转交人工核实",
                "updated_state": {
                    "needs_human_transfer": True,
                    "transfer_reason": "low_quality",
                    "iteration_count": state.get("iteration_count", 0) + 1,
                },
            }
        return self.result or {"response": f"{self.name}:完成"}


@pytest.mark.asyncio
@pytest.mark.parametrize("secondary_domain", ["POLICY", "AFTER_SALES"])
@pytest.mark.parametrize("low_quality", [False, True])
async def test_nine_expert_graph_runs_parallel_and_serial_plans(
    monkeypatch, secondary_domain, low_quality
):
    encoder = SimpleNamespace(encode=lambda text: list(range(len(text) // 4)))
    monkeypatch.setattr("tiktoken.get_encoding", lambda name: encoder)
    monkeypatch.setattr("app.agents.config_loader.is_agent_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(
        "app.agents.config_loader.get_target_agent_for_intent",
        AsyncMock(side_effect=lambda intent, fallback: fallback),
    )
    monkeypatch.setattr("app.agents.config_loader.get_agent_config", AsyncMock(return_value=None))
    monkeypatch.setattr("app.graph.nodes._alog_supervisor_decision", AsyncMock())
    monkeypatch.setattr("app.graph.nodes.extract_and_save_facts.delay", MagicMock())
    monkeypatch.setattr("app.graph.subgraphs._estimate_state_tokens", lambda state: len(str(state)))
    monkeypatch.setattr(
        "app.safety.OutputModerator.moderate", AsyncMock(return_value=SimpleNamespace(is_safe=True))
    )
    experts = {
        name: RecordingExpert(name)
        for name in (
            "order_agent",
            "after_sales",
            "policy_agent",
            "logistics",
            "account",
            "payment",
            "product",
            "cart",
            "complaint",
        )
    }
    pending = {
        "primary_intent": secondary_domain,
        "secondary_intent": "CONSULT" if secondary_domain == "POLICY" else "APPLY",
        "slots": {"order_sn": "SN002", "action_type": "REFUND"},
        "raw_query": "第二个业务请求",
    }
    router = RecordingExpert(
        "router",
        {
            "response": "",
            "updated_state": {
                "intent_result": {"primary_intent": "ORDER", "secondary_intent": "QUERY"},
                "slots": {"order_sn": "SN001", "pending_intents": [pending]},
                "iteration_count": 1,
            },
        },
    )
    supervisor = SupervisorAgent(MagicMock())
    monkeypatch.setattr(supervisor, "_load_config", AsyncMock())
    monkeypatch.setattr(supervisor, "_resolve_experiment_prompt", AsyncMock(return_value=None))
    evaluator = MagicMock()
    evaluator.evaluate = AsyncMock(return_value={"confidence_score": 0.1 if low_quality else 0.95})
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="两个业务请求均已处理"))
    workflow = create_workflow(
        router,
        experts["policy_agent"],
        experts["order_agent"],
        experts["logistics"],
        experts["account"],
        experts["payment"],
        evaluator,
        supervisor_agent=supervisor,
        product_agent=experts["product"],
        cart_agent=experts["cart"],
        complaint_agent=experts["complaint"],
        after_sales_agent=experts["after_sales"],
        llm=llm,
    )
    assert set(experts).issubset(workflow.nodes)
    assert {"supervisor_node", "synthesis_node", "evaluator_node", "decider_node"}.issubset(
        workflow.nodes
    )
    updates = []
    result = {}
    async for kind, event in workflow.compile().astream(
        make_agent_state(
            question="查订单SN001，另外第二个业务请求",
            user_id=42,
            thread_id="u42:s1",
        ),
        stream_mode=["updates", "values"],
    ):
        if kind == "updates":
            updates.append(event)
        else:
            result = event
    assert sum("decider_node" in update for update in updates) == 1
    selected = experts["policy_agent" if secondary_domain == "POLICY" else "after_sales"]
    assert len(experts["order_agent"].received) == 1
    assert len(selected.received) == 1
    assert selected.received[0]["user_id"] == 42
    assert selected.received[0]["intent_result"]["primary_intent"] == secondary_domain
    assert selected.received[0]["slots"]["order_sn"] == "SN002"
    assert result["answer"] == ("已转交人工核实" if low_quality else "两个业务请求均已处理")
    assert result["needs_human_transfer"] is low_quality
    assert result["confidence_score"] == (0.1 if low_quality else 0.95)
    evaluator.evaluate.assert_awaited_once()
