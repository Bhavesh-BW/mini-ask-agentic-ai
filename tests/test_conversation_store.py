"""Unit tests for the ConversationStore abstraction and InMemoryConversationStore."""

import pytest

from app.agent.models import ChatMessage
from app.context.conversation_store import InMemoryConversationStore


@pytest.mark.asyncio
async def test_get_messages_returns_empty_list_for_new_conversation() -> None:
    """Test that querying a new conversation_id returns an empty list."""
    store = InMemoryConversationStore()
    messages = await store.get_messages("non-existent-conv")
    assert messages == []


@pytest.mark.asyncio
async def test_append_message_preserves_order_and_content() -> None:
    """Test appending user and assistant messages in sequence."""
    store = InMemoryConversationStore()
    conv_id = "conv-order-test"

    msg1 = ChatMessage(role="user", content="Hello, my name is Alice.")
    msg2 = ChatMessage(role="assistant", content="Hello Alice! How can I help you?")
    msg3 = ChatMessage(role="user", content="What is the weather today?")

    await store.append_message(conv_id, msg1)
    await store.append_message(conv_id, msg2)
    await store.append_message(conv_id, msg3)

    history = await store.get_messages(conv_id)
    assert len(history) == 3
    assert history[0].role == "user"
    assert history[0].content == "Hello, my name is Alice."
    assert history[1].role == "assistant"
    assert history[1].content == "Hello Alice! How can I help you?"
    assert history[2].role == "user"
    assert history[2].content == "What is the weather today?"


@pytest.mark.asyncio
async def test_conversation_isolation() -> None:
    """Verify that different conversation_ids maintain completely isolated histories."""
    store = InMemoryConversationStore()

    await store.append_message(
        "conversation-001",
        ChatMessage(role="user", content="Secret message for 001"),
    )
    await store.append_message(
        "conversation-002",
        ChatMessage(role="user", content="Message for 002"),
    )

    history_1 = await store.get_messages("conversation-001")
    history_2 = await store.get_messages("conversation-002")

    assert len(history_1) == 1
    assert history_1[0].content == "Secret message for 001"

    assert len(history_2) == 1
    assert history_2[0].content == "Message for 002"


@pytest.mark.asyncio
async def test_clear_conversation() -> None:
    """Verify that clear_conversation only removes history for the specified conversation."""
    store = InMemoryConversationStore()

    await store.append_message(
        "conv-to-clear",
        ChatMessage(role="user", content="Will be deleted"),
    )
    await store.append_message(
        "conv-to-keep",
        ChatMessage(role="user", content="Will remain"),
    )

    await store.clear_conversation("conv-to-clear")

    assert await store.get_messages("conv-to-clear") == []
    history_keep = await store.get_messages("conv-to-keep")
    assert len(history_keep) == 1
    assert history_keep[0].content == "Will remain"
