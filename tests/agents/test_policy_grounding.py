"""Reject unsupported citations and unreliable retrieval review results."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.policy import (
    _FALLBACK_RESPONSE,
    PolicyAgent,
    SelfRAGResult,
    SelfReflectionResult,
)
from app.models.state import make_agent_state


@pytest.mark.asyncio
async def test_policy_unknown_citation_is_rejected():
    agent = PolicyAgent(retriever=MagicMock(), llm=MagicMock())
    result = await agent._verify_citations("七天可退。[来源: invented.pdf]", ["returns.md"])
    assert result.has_citations is False
    assert result.unknown_sources == ["invented.pdf"]


@pytest.mark.asyncio
async def test_policy_valid_subset_of_sources_is_accepted():
    agent = PolicyAgent(retriever=MagicMock(), llm=MagicMock())
    result = await agent._verify_citations(
        "七天可退。[来源: returns.md]", ["returns.md", "other.md"]
    )
    assert result.has_citations is True


@pytest.mark.asyncio
async def test_policy_adequacy_failure_returns_insufficient_evidence():
    llm = MagicMock()
    llm.with_structured_output.side_effect = RuntimeError("review unavailable")
    agent = PolicyAgent(retriever=MagicMock(), llm=llm)
    from app.retrieval.retriever import RetrievedChunk

    result = await agent._assess_retrieval_adequacy(
        "退货", [RetrievedChunk(content="七天", source="p", score=0.9)]
    )
    assert result.adequacy == "no"
    assert result.confidence == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,hallucination",
    [
        ("可退货。", False),
        ("可退货。[来源: fake.md]", False),
        ("可退货。[来源: returns.md]", True),
    ],
)
async def test_policy_ungrounded_generation_returns_fallback(answer, hallucination, monkeypatch):
    agent = PolicyAgent(retriever=MagicMock(), llm=MagicMock())
    monkeypatch.setattr(agent, "_load_config", AsyncMock())
    monkeypatch.setattr(agent, "_resolve_experiment_prompt", AsyncMock(return_value=None))
    monkeypatch.setattr(agent, "_get_few_shot_examples", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_create_messages", MagicMock(return_value=[]))
    monkeypatch.setattr(agent, "_call_llm", AsyncMock(return_value=answer))
    monkeypatch.setattr(
        agent,
        "_retrieve_knowledge",
        AsyncMock(
            return_value={
                "chunks": ["七天可退"],
                "similarities": [0.9],
                "sources": ["returns.md"],
                "self_rag": SelfRAGResult(retrieval_adequacy="yes", adequacy_confidence=0.9),
            }
        ),
    )
    monkeypatch.setattr(
        agent,
        "_self_reflect",
        AsyncMock(
            return_value=SelfReflectionResult(
                quality_score=0.9,
                is_hallucination=hallucination,
            )
        ),
    )
    result = await agent.process(make_agent_state(question="退货政策", user_id=1))
    assert result["response"] == _FALLBACK_RESPONSE
    assert result["updated_state"]["self_rag"]["fallback_triggered"] is True
