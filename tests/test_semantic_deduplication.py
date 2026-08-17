"""Integration tests for Phase 4.1 Semantic Deduplication, Atomic Extraction, and False-Positive Prevention."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.api.routes.chat import get_llm_client
from app.context.conversation_store import InMemoryConversationStore
from app.context.summary_store import InMemorySummaryStore
from app.main import app
from app.memory.models import MemoryType
from app.memory.store import InMemoryMemoryStore


class MultiResponseLLMClient(LLMClient):
    """Mock LLM client that can return different canned responses based on prompt inspection."""

    def __init__(self) -> None:
        self.generate_mock = AsyncMock(side_effect=self._mock_generate)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)

    async def _mock_generate(self, system_prompt: str, messages: list) -> str:
        user_content = messages[-1]["content"] if messages else ""

        # 1. Extractor Prompts
        if "Extract any durable long-term memories" in user_content:
            if "learning Agentic AI and building mini-ask-agentic-ai" in user_content:
                # Compound memory decomposition into 2 atomic facts
                return """{
                  "memories": [
                    {
                      "content": "User is learning Agentic AI.",
                      "memory_type": "GOAL",
                      "importance": 4,
                      "confidence": 1.0
                    },
                    {
                      "content": "User is building 'mini-ask-agentic-ai'.",
                      "memory_type": "PROJECT",
                      "importance": 5,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "learning about Agentic AI" in user_content or "goal is to learn about Agentic AI" in user_content or "learning Agentic AI" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User is learning Agentic AI.",
                      "memory_type": "GOAL",
                      "importance": 4,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "prefer Docker" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User prefers Docker for containerization.",
                      "memory_type": "PREFERENCE",
                      "importance": 3,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "prefer Python" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User prefers Python.",
                      "memory_type": "PREFERENCE",
                      "importance": 4,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "switched from PostgreSQL to SQLite" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User prefers SQLite for local storage.",
                      "memory_type": "PREFERENCE",
                      "importance": 4,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "name is Rahul" in user_content or "Rahul" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User's name is Rahul.",
                      "memory_type": "USER_PROFILE",
                      "importance": 5,
                      "confidence": 1.0
                    }
                  ]
                }"""
            elif "name is Bhavesh" in user_content or "Bhavesh" in user_content:
                return """{
                  "memories": [
                    {
                      "content": "User's name is Bhavesh.",
                      "memory_type": "USER_PROFILE",
                      "importance": 5,
                      "confidence": 1.0
                    }
                  ]
                }"""
            else:
                return '{"memories": []}'

        # 2. Reconciler Prompts
        if "Decide the reconciliation action" in user_content:
            if "Docker" in user_content:
                # False positive check: Docker is compatible with Python -> ADD
                return """{
                  "action": "ADD",
                  "target_id": null,
                  "reason": "Docker preference is compatible and distinct from Python preference."
                }"""
            elif "SQLite" in user_content:
                # Update check
                return """{
                  "action": "UPDATE",
                  "target_id": null,
                  "updated_content": "User prefers SQLite for local storage.",
                  "reason": "Updates previous database preference."
                }"""
            elif "Rahul" in user_content:
                # Name update check (Bhavesh -> Rahul)
                return """{
                  "action": "UPDATE",
                  "target_id": null,
                  "updated_content": "User's name is Rahul.",
                  "reason": "Updates user name."
                }"""
            else:
                return """{
                  "action": "NOOP",
                  "target_id": null,
                  "reason": "Semantically equivalent learning goal."
                }"""

        # 3. Default Chat Response
        return "I have noted that."


@pytest.mark.asyncio
async def test_semantic_deduplication_rephrasings_produce_single_record() -> None:
    """Turn 1, 2, and 3 state the same fact in different ways -> Exactly 1 active memory in store."""
    mock_llm = MultiResponseLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Turn 1
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "Bhavesh is learning Agentic AI."},
        )
        # Turn 2
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "User is learning about Agentic AI."},
        )
        # Turn 3
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "The user's goal is to learn about Agentic AI."},
        )

    app.dependency_overrides.clear()

    active = await store.get_active_memories(user_id="default_user")
    assert len(active) == 1
    assert active[0].memory_type == MemoryType.GOAL
    assert "learning Agentic AI" in active[0].content


@pytest.mark.asyncio
async def test_compound_memory_decomposed_into_atomic_records() -> None:
    """Compound statement decomposed into two distinct atomic records (GOAL and PROJECT)."""
    mock_llm = MultiResponseLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/api/v1/chat",
            json={
                "conversation_id": "c1",
                "message": "Bhavesh is learning Agentic AI and building mini-ask-agentic-ai.",
            },
        )

    app.dependency_overrides.clear()

    active = await store.get_active_memories(user_id="default_user")
    assert len(active) == 2

    types = {m.memory_type for m in active}
    assert MemoryType.GOAL in types
    assert MemoryType.PROJECT in types


@pytest.mark.asyncio
async def test_false_positive_reconciliation_preserves_distinct_facts() -> None:
    """False-positive prevention: Distinct facts in the same category are both preserved as active."""
    mock_llm = MultiResponseLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Preference 1: Python
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "I prefer Python."},
        )
        # Preference 2: Docker
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "I prefer Docker for containerization."},
        )

    app.dependency_overrides.clear()

    active = await store.get_active_memories(user_id="default_user", memory_type=MemoryType.PREFERENCE)
    assert len(active) == 2
    contents = [m.content for m in active]
    assert any("Python" in c for c in contents)
    assert any("Docker" in c for c in contents)


@pytest.mark.asyncio
async def test_user_profile_name_update_via_chat_endpoint() -> None:
    """Regression Test: Changing name from Bhavesh to Rahul via API sets active name to Rahul with zero duplicates."""
    mock_llm = MultiResponseLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    app.state.memory_store = store
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Turn 1: Name is Bhavesh
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "My name is Bhavesh."},
        )

        # Verify initial memory
        mems1 = await store.get_active_memories(user_id="default_user", memory_type=MemoryType.USER_PROFILE)
        assert len(mems1) == 1
        assert mems1[0].content == "User's name is Bhavesh."

        # Turn 2: Name changed to Rahul
        await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "Actually, my name is Rahul."},
        )

    app.dependency_overrides.clear()

    # Verify only ONE active record remains in USER_PROFILE and it is Rahul
    mems2 = await store.get_active_memories(user_id="default_user", memory_type=MemoryType.USER_PROFILE)
    assert len(mems2) == 1
    assert mems2[0].content == "User's name is Rahul."
    assert mems2[0].is_active is True

    # Verify old Bhavesh record is inactive
    all_records = list(store._records.values())
    bhavesh_records = [r for r in all_records if "Bhavesh" in r.content]
    assert len(bhavesh_records) == 1
    assert bhavesh_records[0].is_active is False
