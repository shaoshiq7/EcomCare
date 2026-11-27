from langgraph.types import Send

from app.intent.multi_intent import are_independent
from app.intent.taxonomy import INTENT_AGENT_MAP
from app.models.state import AgentState


def plan_dispatch(
    agent_queue: list[str], intent_queue: list[str], completed: list[str]
) -> tuple[str, list[str]]:
    completed_set = set(completed)
    remaining = [
        (intent, agent)
        for intent, agent in zip(intent_queue, agent_queue, strict=True)
        if agent not in completed_set
    ]

    if not remaining:
        return "done", []

    all_independent = True
    for i in range(len(remaining)):
        for j in range(i + 1, len(remaining)):
            if not are_independent(remaining[i][0], remaining[j][0]):
                all_independent = False
                break
        if not all_independent:
            break

    if all_independent and len(remaining) > 1:
        return "parallel", [agent for _, agent in remaining]

    return "serial", [remaining[0][1]]


def state_for_agent(agent_name: str, state: AgentState) -> AgentState:
    """Project the matching sub-intent while retaining authenticated context.

    Projection returns a new mapping. The supervisor's original plan remains
    available in the parent state for serial execution and final synthesis.
    """
    projected = state.copy()
    primary = state.get("intent_result") or {}
    slots = state.get("slots") or {}
    candidates = [primary, *slots.get("pending_intents", [])]
    for candidate in candidates:
        domain = candidate.get("primary_intent", "OTHER")
        if INTENT_AGENT_MAP.get(domain) == agent_name:
            intent = dict(candidate)
            selected_slots = dict(
                (candidate.get("slots") or slots)
                if candidate is primary
                else (candidate.get("slots") or {})
            )
            selected_slots.pop("pending_intents", None)
            intent["slots"] = selected_slots
            projected["intent_result"] = intent
            projected["slots"] = selected_slots
            if candidate.get("raw_query"):
                projected["question"] = candidate["raw_query"]
            break
    return projected


def build_parallel_sends(agent_names: list[str], state: AgentState) -> list[Send]:
    """Give each Send the conversation context and its own business intent."""
    return [Send(name, state_for_agent(name, state)) for name in agent_names]
