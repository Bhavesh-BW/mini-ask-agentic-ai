"""Unit tests for the Agent orchestration core with multi-turn conversation context and persistent memory."""

import pytest
from unittest.mock import AsyncMock

from app.agent.agent import Agent
from app.agent.llm import LLMClient, LLMConnectionError
from app.context.context_manager import ContextManager
from app.context.conversation_store import InMemoryConversationStore
from app.memory.extractor import LLMMemoryExtractor
from app.memory.models import MemoryType
from app.memory.store import InMemoryMemoryStore


class MockLLMClient(LLMClient):
    """Mock LLM client implementation for testing."""

    def __init__(self, response_text: str = "Mocked LLM answer") -> None:
        self.response_text = response_text
        self.generate_mock = AsyncMock(return_value=response_text)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)


@pytest.mark.asyncio
async def test_agent_first_message_has_no_previous_history() -> None:
    """Verify that a first message in a new conversation sends only the single user turn to LLMClient."""
    mock_llm = MockLLMClient(response_text="Hello! Nice to meet you.")
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()
    system_prompt = "You are a helpful AI assistant."

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        system_prompt=system_prompt,
    )

    response = await agent.handle_message(
        conversation_id="conv-001",
        message="My name is Bhavesh.",
    )

    assert response == "Hello! Nice to meet you."

    # Verify exact messages sent to LLMClient
    mock_llm.generate_mock.assert_awaited_once_with(
        system_prompt=system_prompt,
        messages=[
            {"role": "user", "content": "My name is Bhavesh."},
        ],
    )

    # Verify messages are persisted in store
    history = await conversation_store.get_messages("conv-001")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[0].content == "My name is Bhavesh."
    assert history[1].role == "assistant"
    assert history[1].content == "Hello! Nice to meet you."


@pytest.mark.asyncio
async def test_agent_second_message_receives_previous_turn_as_context() -> None:
    """Verify that the second message in the same conversation receives previous history + current turn."""
    mock_llm = MockLLMClient(response_text="Initial response")
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()
    system_prompt = "You are a helpful AI assistant."

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        system_prompt=system_prompt,
    )

    # Turn 1
    mock_llm.generate_mock.return_value = "Hello Bhavesh, how can I assist you today?"
    await agent.handle_message(
        conversation_id="conv-001",
        message="My name is Bhavesh.",
    )

    # Turn 2
    mock_llm.generate_mock.reset_mock()
    mock_llm.generate_mock.return_value = "Your name is Bhavesh."
    response_2 = await agent.handle_message(
        conversation_id="conv-001",
        message="What is my name?",
    )

    assert response_2 == "Your name is Bhavesh."

    # Verify exact message list sent to LLM on Turn 2
    mock_llm.generate_mock.assert_awaited_once_with(
        system_prompt=system_prompt,
        messages=[
            {"role": "user", "content": "My name is Bhavesh."},
            {"role": "assistant", "content": "Hello Bhavesh, how can I assist you today?"},
            {"role": "user", "content": "What is my name?"},
        ],
    )

    # Verify all 4 turns are persisted
    history = await conversation_store.get_messages("conv-001")
    assert len(history) == 4
    assert history[0].content == "My name is Bhavesh."
    assert history[1].content == "Hello Bhavesh, how can I assist you today?"
    assert history[2].content == "What is my name?"
    assert history[3].content == "Your name is Bhavesh."


@pytest.mark.asyncio
async def test_agent_retrieves_and_injects_persistent_memories() -> None:
    """Verify that Agent retrieves persistent memories and passes them to ContextManager."""
    mock_llm = MockLLMClient(response_text="You are Bhavesh.")
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()
    memory_store = InMemoryMemoryStore()

    # Pre-seed persistent memory
    await memory_store.save_memory(
        user_id="default_user",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        memory_store=memory_store,
        system_prompt="You are a helpful assistant.",
    )

    await agent.handle_message(
        conversation_id="conv-mem-test",
        message="What is my name?",
    )

    mock_llm.generate_mock.assert_awaited_once()
    call_args = mock_llm.generate_mock.call_args.kwargs
    messages = call_args["messages"]

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Relevant persistent memories about the user:" in messages[0]["content"]
    assert "[USER_PROFILE] User's name is Bhavesh." in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "What is my name?"}


@pytest.mark.asyncio
async def test_agent_extract_and_persist_memories_hook() -> None:
    """Verify that Agent's extract_and_persist_memories hook runs without error and saves memories."""
    mock_llm = MockLLMClient(
        response_text='{"memories": [{"content": "User lives in Pune.", "memory_type": "USER_PROFILE", "importance": 4, "confidence": 1.0}]}'
    )
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()
    memory_store = InMemoryMemoryStore()
    memory_extractor = LLMMemoryExtractor(llm_client=mock_llm)

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        memory_store=memory_store,
        memory_extractor=memory_extractor,
        system_prompt="Assistant prompt",
    )

    await agent.extract_and_persist_memories(
        user_id="default_user",
        conversation_id="conv-extract",
        user_message="I live in Pune.",
        assistant_response="Pune is a nice city.",
    )

    saved = await memory_store.get_active_memories(user_id="default_user")
    assert len(saved) == 1
    assert saved[0].content == "User lives in Pune."
    assert saved[0].memory_type == MemoryType.USER_PROFILE


@pytest.mark.asyncio
async def test_agent_different_conversations_are_isolated() -> None:
    """Verify that conversation-002 does NOT receive history from conversation-001."""
    mock_llm = MockLLMClient(response_text="Hello Bhavesh")
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()
    system_prompt = "You are a helpful AI assistant."

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        system_prompt=system_prompt,
    )

    # Turn in conversation-001
    await agent.handle_message(
        conversation_id="conversation-001",
        message="My name is Bhavesh.",
    )

    # Turn in conversation-002
    mock_llm.generate_mock.reset_mock()
    mock_llm.generate_mock.return_value = "I do not know your name yet."
    response = await agent.handle_message(
        conversation_id="conversation-002",
        message="What is my name?",
    )

    assert response == "I do not know your name yet."

    # Verify conversation-002 received ONLY its own message
    mock_llm.generate_mock.assert_awaited_once_with(
        system_prompt=system_prompt,
        messages=[
            {"role": "user", "content": "What is my name?"},
        ],
    )


@pytest.mark.asyncio
async def test_agent_failed_llm_call_does_not_persist_history() -> None:
    """Verify that a failed LLM call does not store corrupted assistant or user turns in history."""
    mock_llm = MockLLMClient()
    mock_llm.generate_mock.side_effect = LLMConnectionError("Ollama daemon unreachable.")
    context_manager = ContextManager()
    conversation_store = InMemoryConversationStore()

    agent = Agent(
        llm_client=mock_llm,
        context_manager=context_manager,
        conversation_store=conversation_store,
        system_prompt="Test Prompt",
    )

    with pytest.raises(LLMConnectionError, match="Ollama daemon unreachable."):
        await agent.handle_message(
            conversation_id="conv-fail",
            message="This request will fail",
        )

    # Conversation history should remain completely empty
    history = await conversation_store.get_messages("conv-fail")
    assert history == []
