"""Integration/API tests for the /api/v1/chat endpoint with multi-turn context, summarization, and persistent memory."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from app.api.routes.chat import get_llm_client
from app.agent.llm import LLMClient, LLMConnectionError, LLMModelNotFoundError
from app.context.conversation_store import InMemoryConversationStore
from app.context.summary_store import InMemorySummaryStore
from app.memory.models import MemoryType
from app.memory.store import InMemoryMemoryStore
from app.main import app


class FakeLLMClient(LLMClient):
    """Test double for LLMClient."""

    def __init__(self, answer: str = "Test response from LLM"):
        self.answer = answer
        self.generate_mock = AsyncMock(return_value=answer)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)


@pytest.mark.asyncio
async def test_chat_endpoint_success() -> None:
    """Test successful chat message flow with a mocked LLM client."""
    fake_llm = FakeLLMClient(answer="Agentic AI systems can perceive, reason, and act.")
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "conversation_id": "conv-test-001",
            "message": "Explain Agentic AI.",
        }
        response = await client.post("/api/v1/chat", json=payload)

        assert response.status_code == 200
        data = response.json()
        assert data["conversation_id"] == "conv-test-001"
        assert data["response"] == "Agentic AI systems can perceive, reason, and act."

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_multi_turn_context_and_isolation() -> None:
    """Test multi-turn context persistence for conversation-001 and strict isolation from conversation-002."""
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    # Ensure clean shared stores on app state
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()
    app.state.memory_store = InMemoryMemoryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # --------------------------------------------------------------------
        # Turn 1 (conversation-001): "My name is Bhavesh."
        # --------------------------------------------------------------------
        fake_llm.generate_mock.return_value = "Hello Bhavesh! How can I help you today?"
        resp1 = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conversation-001", "message": "My name is Bhavesh."},
        )
        assert resp1.status_code == 200
        assert resp1.json()["response"] == "Hello Bhavesh! How can I help you today?"

        # Verify initial chat call had only the first user message
        turn1_call_args = fake_llm.generate_mock.call_args_list[0].kwargs
        assert turn1_call_args["messages"] == [
            {"role": "user", "content": "My name is Bhavesh."},
        ]

        # --------------------------------------------------------------------
        # Turn 2 (conversation-001): "What is my name?"
        # --------------------------------------------------------------------
        fake_llm.generate_mock.reset_mock()
        fake_llm.generate_mock.return_value = "Your name is Bhavesh."
        resp2 = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conversation-001", "message": "What is my name?"},
        )
        assert resp2.status_code == 200
        assert resp2.json()["response"] == "Your name is Bhavesh."

        # Verify chat call for Turn 2 contained exact previous user, assistant, and current user turns
        turn2_call_args = fake_llm.generate_mock.call_args_list[0].kwargs
        assert turn2_call_args["messages"] == [
            {"role": "user", "content": "My name is Bhavesh."},
            {"role": "assistant", "content": "Hello Bhavesh! How can I help you today?"},
            {"role": "user", "content": "What is my name?"},
        ]

        # --------------------------------------------------------------------
        # Turn 3 (conversation-002): "What is my name?" (ISOLATION CHECK)
        # --------------------------------------------------------------------
        fake_llm.generate_mock.reset_mock()
        fake_llm.generate_mock.return_value = "I don't know your name yet."
        resp3 = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conversation-002", "message": "What is my name?"},
        )
        assert resp3.status_code == 200
        assert resp3.json()["response"] == "I don't know your name yet."

        # Verify conversation-002 received ZERO history from conversation-001
        turn3_call_args = fake_llm.generate_mock.call_args_list[0].kwargs
        assert turn3_call_args["messages"] == [
            {"role": "user", "content": "What is my name?"},
        ]

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_cross_session_persistent_memory_recall() -> None:
    """Test scenario: Save memory in conversation-001 -> new conversation-002 retrieves persistent memory."""
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    # Persistent memory store survives across session/store resets
    shared_memory_store = InMemoryMemoryStore()
    app.state.memory_store = shared_memory_store
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # Pre-seed persistent memory for default_user
    await shared_memory_store.save_memory(
        user_id="default_user",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
        source_conversation_id="conversation-001",
    )

    # Simulate fresh session in conversation-002 (with zero conversation history!)
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        fake_llm.generate_mock.reset_mock()
        fake_llm.generate_mock.return_value = "Your name is Bhavesh."

        resp = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conversation-002", "message": "What is my name?"},
        )
        assert resp.status_code == 200
        assert resp.json()["response"] == "Your name is Bhavesh."

        # Verify that conversation-002 received the persistent memory in its prompt context
        call_args = fake_llm.generate_mock.call_args_list[0].kwargs
        messages_sent = call_args["messages"]

        assert len(messages_sent) == 2
        assert messages_sent[0]["role"] == "system"
        assert "Relevant persistent memories about the user:" in messages_sent[0]["content"]
        assert "[USER_PROFILE] User's name is Bhavesh." in messages_sent[0]["content"]
        assert messages_sent[1] == {"role": "user", "content": "What is my name?"}

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_incremental_summarization_after_budget_exceeded() -> None:
    """Test that conversations exceeding MAX_RECENT_MESSAGES trigger incremental summarization."""
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    # Ensure clean shared stores
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()
    app.state.memory_store = InMemoryMemoryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Turn 1
        fake_llm.generate_mock.return_value = "A1"
        await client.post("/api/v1/chat", json={"conversation_id": "conv-long", "message": "U1"})

        # Turn 2
        fake_llm.generate_mock.return_value = "A2"
        await client.post("/api/v1/chat", json={"conversation_id": "conv-long", "message": "U2"})

        # Turn 3 (now history has 4 messages: U1, A1, U2, A2)
        fake_llm.generate_mock.return_value = "A3"
        await client.post("/api/v1/chat", json={"conversation_id": "conv-long", "message": "U3"})

        # Turn 4 (now history has 6 messages: U1, A1, U2, A2, U3, A3. Exceeds MAX_RECENT_MESSAGES=4)
        # Summarizer will be invoked to summarize [U1, A1], then main LLM will be invoked
        fake_llm.generate_mock.reset_mock()
        fake_llm.generate_mock.side_effect = [
            "Summary: User initiated conversation with U1.",  # Summarizer response
            "A4 Response",  # Chat response
            '{"memories": []}',  # Background memory extractor response
        ]

        resp4 = await client.post("/api/v1/chat", json={"conversation_id": "conv-long", "message": "U4"})
        assert resp4.status_code == 200
        assert resp4.json()["response"] == "A4 Response"

        # Verify summary was stored in SummaryStore
        summary_obj = await app.state.summary_store.get_summary("conv-long")
        assert summary_obj is not None
        assert summary_obj.summary_text == "Summary: User initiated conversation with U1."
        assert summary_obj.last_summarized_index == 2

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_validation_empty_message() -> None:
    """Test that an empty or whitespace-only message returns HTTP 422."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Blank message
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conv-001", "message": "   "},
        )
        assert response.status_code == 422

        # Empty string message
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conv-001", "message": ""},
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_validation_empty_conversation_id() -> None:
    """Test that an empty conversation_id returns HTTP 422."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "   ", "message": "Valid message"},
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_ollama_connection_error_returns_503() -> None:
    """Test that LLMConnectionError results in HTTP 503 Service Unavailable."""
    failing_llm = FakeLLMClient()
    failing_llm.generate_mock.side_effect = LLMConnectionError(
        "Cannot connect to Ollama server at 'http://localhost:11434'."
    )
    app.dependency_overrides[get_llm_client] = lambda: failing_llm

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conv-err", "message": "Hello"},
        )
        assert response.status_code == 503
        data = response.json()
        assert "Cannot connect to Ollama server" in data["detail"]

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_ollama_model_not_found_returns_503() -> None:
    """Test that LLMModelNotFoundError results in HTTP 503 Service Unavailable."""
    failing_llm = FakeLLMClient()
    failing_llm.generate_mock.side_effect = LLMModelNotFoundError(
        "Model 'non-existent-model' not found in Ollama."
    )
    app.dependency_overrides[get_llm_client] = lambda: failing_llm

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "conv-err-2", "message": "Hello"},
        )
        assert response.status_code == 503
        data = response.json()
        assert "Model 'non-existent-model' not found" in data["detail"]

    app.dependency_overrides.clear()
