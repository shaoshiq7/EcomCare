"""Token counting must not abort a conversation during tokenizer outages."""

from unittest.mock import patch

from app.context.token_budget import MemoryTokenBudget


def test_token_budget_falls_back_when_tokenizer_download_is_unavailable():
    with patch("tiktoken.get_encoding", side_effect=OSError("offline")):
        budget = MemoryTokenBudget()
    assert budget.estimate_tokens("test text") > 0
