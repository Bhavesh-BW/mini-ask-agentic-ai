"""Unit tests for the SummaryStore abstraction and InMemorySummaryStore."""

import pytest

from app.context.summary_store import ConversationSummary, InMemorySummaryStore


@pytest.mark.asyncio
async def test_get_summary_returns_none_for_new_conversation() -> None:
    """Test that a new conversation has no summary state initially."""
    store = InMemorySummaryStore()
    summary = await store.get_summary("conv-new")
    assert summary is None


@pytest.mark.asyncio
async def test_set_and_get_summary() -> None:
    """Test saving and retrieving a conversation summary."""
    store = InMemorySummaryStore()
    conv_id = "conv-summary-test"

    summary_obj = ConversationSummary(
        summary_text="The user is Bhavesh from Pune.",
        last_summarized_index=4,
    )
    await store.set_summary(conv_id, summary_obj)

    retrieved = await store.get_summary(conv_id)
    assert retrieved is not None
    assert retrieved.summary_text == "The user is Bhavesh from Pune."
    assert retrieved.last_summarized_index == 4


@pytest.mark.asyncio
async def test_summary_isolation_between_conversations() -> None:
    """Verify that summaries for different conversation_ids are isolated."""
    store = InMemorySummaryStore()

    await store.set_summary(
        "conv-001",
        ConversationSummary(summary_text="Summary for 001", last_summarized_index=2),
    )
    await store.set_summary(
        "conv-002",
        ConversationSummary(summary_text="Summary for 002", last_summarized_index=4),
    )

    s1 = await store.get_summary("conv-001")
    s2 = await store.get_summary("conv-002")

    assert s1 is not None and s1.summary_text == "Summary for 001"
    assert s2 is not None and s2.summary_text == "Summary for 002"


@pytest.mark.asyncio
async def test_clear_summary() -> None:
    """Verify that clearing summary affects only the target conversation."""
    store = InMemorySummaryStore()

    await store.set_summary(
        "conv-to-clear",
        ConversationSummary(summary_text="To be cleared", last_summarized_index=2),
    )
    await store.set_summary(
        "conv-to-keep",
        ConversationSummary(summary_text="To remain", last_summarized_index=2),
    )

    await store.clear_summary("conv-to-clear")

    assert await store.get_summary("conv-to-clear") is None
    keep = await store.get_summary("conv-to-keep")
    assert keep is not None
    assert keep.summary_text == "To remain"
