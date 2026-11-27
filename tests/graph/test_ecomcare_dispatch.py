"""Regression tests for user context and per-expert intent dispatch."""

from app.graph.parallel import build_parallel_sends
from app.models.state import make_agent_state


def test_parallel_dispatch_preserves_user_and_memory_context():
    state = make_agent_state(
        question="查订单SN001，另外运费怎么算",
        user_id=42,
        thread_id="user42:session",
        memory_context={"preferences": [{"key": "color", "value": "blue"}]},
    )
    sends = build_parallel_sends(["order_agent", "policy_agent"], state)
    assert all(send.arg["user_id"] == 42 for send in sends)
    assert all(send.arg["thread_id"] == "user42:session" for send in sends)
    assert all(send.arg["memory_context"] == state["memory_context"] for send in sends)


def test_parallel_dispatch_projects_the_matching_sub_intent():
    state = make_agent_state(
        question="查订单SN001，另外想退货SN002",
        intent_result={"primary_intent": "ORDER", "secondary_intent": "QUERY"},
        slots={
            "order_sn": "SN001",
            "pending_intents": [
                {
                    "primary_intent": "AFTER_SALES",
                    "secondary_intent": "APPLY",
                    "slots": {"order_sn": "SN002", "action_type": "REFUND"},
                    "raw_query": "想退货SN002",
                }
            ],
        },
    )
    send = build_parallel_sends(["after_sales"], state)[0]
    assert send.arg["intent_result"]["primary_intent"] == "AFTER_SALES"
    assert send.arg["slots"]["order_sn"] == "SN002"
    assert state["slots"] is not None
    assert state["slots"]["order_sn"] == "SN001"
