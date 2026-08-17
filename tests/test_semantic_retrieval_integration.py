"""Integration tests for Phase 5.2 Semantic and Vector Memory Retrieval using Qdrant."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.api.routes.chat import get_llm_client
from app.config import Settings
from app.context.conversation_store import InMemoryConversationStore
from app.context.summary_store import InMemorySummaryStore
from app.main import app
from app.memory.models import MemoryType
from app.memory.retriever import HybridMemoryRetriever, InMemoryMemoryRetriever, VectorMemoryRetriever
from app.memory.service import MemoryService
from app.memory.store import InMemoryMemoryStore
from app.memory.vector_index import InMemoryVectorIndex
from tests.test_vector_retriever import SemanticMockEmbeddingClient


class ContextCapturingLLMClient(LLMClient):
    """Mock LLM client that captures messages context for verification."""

    def __init__(self) -> None:
        self.captured_chat_messages: list = []
        self.last_messages: list = []
        self.generate_mock = AsyncMock(side_effect=self._mock_generate)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)

    async def _mock_generate(self, system_prompt: str, messages: list) -> str:
        self.last_messages = messages
        user_content = messages[-1]["content"] if messages else ""
        if "Extract any durable long-term memories" in user_content:
            return '{"memories": []}'
        self.captured_chat_messages = messages
        return "I have answered your query."


@pytest.mark.asyncio
async def test_chat_semantic_retrieval_paraphrase_query() -> None:
    """Agent retrieves 'User is learning Agentic AI.' when user asks semantic paraphrase 'What am I studying?'."""
    mock_llm = ContextCapturingLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()
    settings = Settings(
        memory_retrieval_mode="vector",
        retrieval_vector_min_similarity=0.40,
    )

    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    app.state.memory_store = store
    app.state.vector_index = vector_index
    app.state.embedding_client = embedding_client
    app.state.memory_retriever = vec_retriever
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # 1. Seed store
    mem = await store.save_memory(
        user_id="default_user",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=5,
    )
    # 2. Seed vector index
    await vector_index.upsert_point(
        memory_id=mem.id,
        vector=await embedding_client.embed_text(mem.content),
        user_id="default_user",
        memory_type=mem.memory_type.value,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "What am I studying?"},
        )
        assert response.status_code == 200

    app.dependency_overrides.clear()

    # Verify context messages sent to LLM contain the semantically retrieved memory
    system_grounding = mock_llm.captured_chat_messages[0]["content"]
    assert "Agentic AI" in system_grounding


@pytest.mark.asyncio
async def test_chat_hybrid_retrieval_combines_and_injects_memories() -> None:
    """Hybrid retrieval mode retrieves both semantically matching and lexically matching memories."""
    mock_llm = ContextCapturingLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()
    settings = Settings(
        memory_retrieval_mode="hybrid",
        retrieval_min_score=0.20,
    )

    det_retriever = InMemoryMemoryRetriever(store=store, settings=settings)
    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )
    hybrid_retriever = HybridMemoryRetriever(
        deterministic_retriever=det_retriever,
        vector_retriever=vec_retriever,
        settings=settings,
    )

    app.state.memory_store = store
    app.state.vector_index = vector_index
    app.state.embedding_client = embedding_client
    app.state.memory_retriever = hybrid_retriever
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # Seed store with memories
    mem1 = await store.save_memory(
        user_id="default_user",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
        importance=5,
    )
    await vector_index.upsert_point(
        memory_id=mem1.id,
        vector=await embedding_client.embed_text(mem1.content),
        user_id="default_user",
        memory_type=mem1.memory_type.value,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "c1", "message": "What database do I like?"},
        )
        assert response.status_code == 200

    app.dependency_overrides.clear()

    system_grounding = mock_llm.captured_chat_messages[0]["content"]
    assert "PostgreSQL" in system_grounding


@pytest.mark.asyncio
async def test_memories_reindex_api_endpoint() -> None:
    """Test POST /api/v1/memories/reindex utility endpoint backfills vector points into Qdrant."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()

    app.state.memory_store = store
    app.state.vector_index = vector_index
    app.state.embedding_client = embedding_client

    # Save memory in authoritative store
    record = await store.save_memory(
        user_id="default_user",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
    )
    assert record.id not in vector_index.points

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/memories/reindex",
            params={"batch_size": 10},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 1
    assert data["total_succeeded"] == 1
    assert data["total_failed"] == 0

    # Verify point is now in vector index
    assert record.id in vector_index.points
    assert len(vector_index.points[record.id]["vector"]) == 4
