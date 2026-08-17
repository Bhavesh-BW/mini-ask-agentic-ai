"""Integration tests for Phase 5 Deterministic Memory Retrieval."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.api.routes.chat import get_llm_client
from app.context.conversation_store import InMemoryConversationStore
from app.context.summary_store import InMemorySummaryStore
from app.main import app
from app.memory.models import MemoryType
from app.memory.retriever import InMemoryMemoryRetriever
from app.memory.store import InMemoryMemoryStore


class ContextCapturingLLMClient(LLMClient):
    """Mock LLM client that captures messages context for verification."""

    def __init__(self) -> None:
        self.last_messages: list = []
        self.generate_mock = AsyncMock(side_effect=self._mock_generate)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)

    async def _mock_generate(self, system_prompt: str, messages: list) -> str:
        self.last_messages = messages
        # Return empty extraction JSON if asked to extract memories
        user_content = messages[-1]["content"] if messages else ""
        if "Extract any durable long-term memories" in user_content:
            return '{"memories": []}'
        return "I have responded to your query."


@pytest.mark.asyncio
async def test_chat_retrieval_injects_only_relevant_memories() -> None:
    """Agent retrieves only relevant memories (Python/Docker) and omits unrelated stored memories."""
    mock_llm = ContextCapturingLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.memory_retriever = InMemoryMemoryRetriever(store=store)
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # Seed store with 4 memories
    await store.save_memory(
        user_id="default_user",
        content="User prefers Python for backend.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )
    await store.save_memory(
        user_id="default_user",
        content="User prefers Docker for containers.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )
    await store.save_memory(
        user_id="default_user",
        content="User is learning French cooking.",
        memory_type=MemoryType.GOAL,
        importance=2,
    )
    await store.save_memory(
        user_id="default_user",
        content="User moved to Mumbai.",
        memory_type=MemoryType.USER_PROFILE,
        importance=3,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Query specifically about Python & Docker
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "How do I package my Python app with Docker?"},
        )
        assert response.status_code == 200

    app.dependency_overrides.clear()

    # Verify context messages sent to LLM
    system_grounding = mock_llm.last_messages[0]["content"]
    assert "Python" in system_grounding
    assert "Docker" in system_grounding
    # Unrelated memory must NOT be in the prompt context
    assert "French cooking" not in system_grounding


@pytest.mark.asyncio
async def test_chat_retrieval_unrelated_query_receives_no_memories() -> None:
    """When query is unrelated to any memory, no persistent memories block is injected into context."""
    mock_llm = ContextCapturingLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.memory_retriever = InMemoryMemoryRetriever(store=store)
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # Seed store with technical memories
    await store.save_memory(
        user_id="default_user",
        content="User prefers Python.",
        memory_type=MemoryType.PREFERENCE,
        importance=5,
    )
    await store.save_memory(
        user_id="default_user",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=5,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Completely unrelated query
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "What is the speed of light in vacuum?"},
        )
        assert response.status_code == 200

    app.dependency_overrides.clear()

    # Prompt message sent to LLM should NOT have a persistent memories block
    user_message = mock_llm.last_messages[0]["content"]
    assert "Relevant persistent memories" not in user_message


@pytest.mark.asyncio
async def test_chat_retrieval_specific_unrelated_attribute_query_receives_no_memories() -> None:
    """Regression Test: 'What is my favorite movie?' must not leak unrelated USER_PROFILE memories."""
    mock_llm = ContextCapturingLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.memory_retriever = InMemoryMemoryRetriever(store=store)
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # Seed store with user name and technical interest
    await store.save_memory(
        user_id="default_user",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )
    await store.save_memory(
        user_id="default_user",
        content="User is interested in Computer Vision.",
        memory_type=MemoryType.USER_PROFILE,
        importance=4,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Specific attribute query where no matching memory exists
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "What is my favorite movie?"},
        )
        assert response.status_code == 200

    app.dependency_overrides.clear()

    # Verify no persistent memories block was injected into the prompt context
    user_message = mock_llm.last_messages[0]["content"]
    assert "Relevant persistent memories" not in user_message
    assert "Bhavesh" not in user_message


@pytest.mark.asyncio
async def test_memories_retrieve_debug_api_endpoint() -> None:
    """Test GET /api/v1/memories/retrieve debug endpoint returns diagnostics payload."""
    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.memory_retriever = InMemoryMemoryRetriever(store=store)

    await store.save_memory(
        user_id="default_user",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v1/memories/retrieve",
            params={"query": "Which database do I prefer?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "Which database do I prefer?"
    assert data["total_candidates"] == 1
    assert len(data["selected_records"]) == 1
    assert data["selected_records"][0]["content"] == "User prefers PostgreSQL."
    assert "breakdown" in data["scored_candidates"][0]
