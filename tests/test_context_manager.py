"""Unit tests for ContextManager budget management and incremental summarization."""

import pytest
from unittest.mock import AsyncMock

from app.agent.models import ChatMessage
from app.context.context_manager import ContextManager
from app.context.summarizer import ConversationSummarizer
from app.context.summary_store import ConversationSummary, InMemorySummaryStore


class MockSummarizer(ConversationSummarizer):
    """Mock summarizer for unit testing."""

    def __init__(self, summary_result: str = "Mocked Summary"):
        self.summary_result = summary_result
        self.summarize_mock = AsyncMock(return_value=summary_result)

    async def summarize(
        self,
        existing_summary: str | None,
        new_messages_to_summarize: list[ChatMessage],
    ) -> str:
        return await self.summarize_mock(
            existing_summary=existing_summary,
            new_messages_to_summarize=new_messages_to_summarize,
        )


@pytest.mark.asyncio
async def test_context_manager_within_budget_does_not_summarize() -> None:
    """Verify that when history is <= MAX_RECENT_MESSAGES, no summarization occurs."""
    summary_store = InMemorySummaryStore()
    mock_summarizer = MockSummarizer()

    manager = ContextManager(
        summary_store=summary_store,
        summarizer=mock_summarizer,
        max_recent_messages=4,
        enable_summarization=True,
    )

    history = [
        ChatMessage(role="user", content="Turn 1"),
        ChatMessage(role="assistant", content="Response 1"),
    ]

    context = await manager.build_context(
        conversation_id="conv-001",
        message="Turn 2",
        history=history,
    )

    # Should have Turn 1, Response 1, Turn 2 (no summary)
    assert len(context) == 3
    assert context[0] == {"role": "user", "content": "Turn 1"}
    assert context[1] == {"role": "assistant", "content": "Response 1"}
    assert context[2] == {"role": "user", "content": "Turn 2"}
    mock_summarizer.summarize_mock.assert_not_called()


@pytest.mark.asyncio
async def test_context_manager_exceeding_budget_triggers_incremental_summarization() -> None:
    """Verify that when history exceeds budget, older turns are summarized incrementally."""
    summary_store = InMemorySummaryStore()
    mock_summarizer = MockSummarizer(summary_result="User discussed project setup.")

    manager = ContextManager(
        summary_store=summary_store,
        summarizer=mock_summarizer,
        max_recent_messages=4,
        enable_summarization=True,
    )

    # 6 historical messages (3 exchanges)
    history = [
        ChatMessage(role="user", content="Turn 1"),
        ChatMessage(role="assistant", content="Response 1"),
        ChatMessage(role="user", content="Turn 2"),
        ChatMessage(role="assistant", content="Response 2"),
        ChatMessage(role="user", content="Turn 3"),
        ChatMessage(role="assistant", content="Response 3"),
    ]

    context = await manager.build_context(
        conversation_id="conv-001",
        message="Turn 4",
        history=history,
    )

    # Cutoff should be at index 2 (Turn 1 and Response 1 are summarized)
    # Recent turns are Turn 2, Response 2, Turn 3, Response 3
    mock_summarizer.summarize_mock.assert_awaited_once()
    call_kwargs = mock_summarizer.summarize_mock.call_args.kwargs
    assert call_kwargs["existing_summary"] is None
    assert len(call_kwargs["new_messages_to_summarize"]) == 2
    assert call_kwargs["new_messages_to_summarize"][0].content == "Turn 1"
    assert call_kwargs["new_messages_to_summarize"][1].content == "Response 1"

    # Verify SummaryStore was updated with cutoff index 2
    saved_summary = await summary_store.get_summary("conv-001")
    assert saved_summary is not None
    assert saved_summary.summary_text == "User discussed project setup."
    assert saved_summary.last_summarized_index == 2

    # Verify assembled context structure:
    # [0] = Summary system message
    # [1..4] = Recent 4 turns (Turn 2, Response 2, Turn 3, Response 3)
    # [5] = Current turn (Turn 4)
    assert len(context) == 6
    assert context[0]["role"] == "system"
    assert "User discussed project setup." in context[0]["content"]
    assert context[1] == {"role": "user", "content": "Turn 2"}
    assert context[2] == {"role": "assistant", "content": "Response 2"}
    assert context[3] == {"role": "user", "content": "Turn 3"}
    assert context[4] == {"role": "assistant", "content": "Response 3"}
    assert context[5] == {"role": "user", "content": "Turn 4"}


@pytest.mark.asyncio
async def test_context_manager_preserves_complete_exchange_pairs() -> None:
    """Verify that the boundary does not split a user message from its assistant response."""
    manager = ContextManager(max_recent_messages=3)

    # 4 messages (2 complete exchanges): U0, A0, U1, A1
    history = [
        ChatMessage(role="user", content="U0"),
        ChatMessage(role="assistant", content="A0"),
        ChatMessage(role="user", content="U1"),
        ChatMessage(role="assistant", content="A1"),
    ]

    # With max_recent=3, naive cutoff = 4 - 3 = 1 (A0).
    # Pair alignment advances cutoff to index 2 (U1) so recent messages start with a user turn.
    cutoff = manager._calculate_pair_aligned_cutoff(history, 3)
    assert cutoff == 2
    recent = history[cutoff:]
    assert len(recent) == 2
    assert recent[0].role == "user"
    assert recent[0].content == "U1"
    assert recent[1].role == "assistant"
    assert recent[1].content == "A1"


@pytest.mark.asyncio
async def test_context_manager_summarizer_failure_does_not_crash_request() -> None:
    """Verify that a summarizer error is handled gracefully without failing context assembly."""
    summary_store = InMemorySummaryStore()
    failing_summarizer = MockSummarizer()
    failing_summarizer.summarize_mock.side_effect = RuntimeError("Summarization model timeout")

    manager = ContextManager(
        summary_store=summary_store,
        summarizer=failing_summarizer,
        max_recent_messages=2,
        enable_summarization=True,
    )

    history = [
        ChatMessage(role="user", content="Old Turn 1"),
        ChatMessage(role="assistant", content="Old Response 1"),
        ChatMessage(role="user", content="Recent Turn 2"),
        ChatMessage(role="assistant", content="Recent Response 2"),
    ]

    # Should complete without raising exception
    context = await manager.build_context(
        conversation_id="conv-fail",
        message="Current Turn 3",
        history=history,
    )

    # Context should contain the recent window and current turn
    assert len(context) == 3
    assert context[0] == {"role": "user", "content": "Recent Turn 2"}
    assert context[1] == {"role": "assistant", "content": "Recent Response 2"}
    assert context[2] == {"role": "user", "content": "Current Turn 3"}
