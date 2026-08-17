"""Unit tests for VectorMemoryRetriever using VectorIndex and EmbeddingClient."""

import pytest
from typing import List

from app.config import Settings
from app.memory.embedding import MockEmbeddingClient
from app.memory.models import MemoryType
from app.memory.retriever import VectorMemoryRetriever
from app.memory.store import InMemoryMemoryStore
from app.memory.vector_index import InMemoryVectorIndex


class SemanticMockEmbeddingClient(MockEmbeddingClient):
    """Mock embedding client returning predefined semantic vectors for key concepts."""

    def __init__(self) -> None:
        super().__init__(dimension=4, model_name="semantic-mock")

    async def embed_text(self, text: str) -> List[float]:
        t = text.lower()
        # Studying / Agentic AI dimension: [1, 0, 0, 0]
        if "studying" in t or "learning" in t or "agentic ai" in t or "course" in t:
            return [1.0, 0.0, 0.0, 0.0]
        # Database / Postgres dimension: [0, 1, 0, 0]
        if "database" in t or "postgres" in t or "sql" in t or "data store" in t:
            return [0.0, 1.0, 0.0, 0.0]
        # Computer Vision / Face Recognition dimension: [0, 0, 1, 0]
        if "computer vision" in t or "face recognition" in t or "vision" in t:
            return [0.0, 0.0, 1.0, 0.0]
        # Unrelated: [0, 0, 0, 1]
        return [0.0, 0.0, 0.0, 1.0]


@pytest.mark.asyncio
async def test_vector_retriever_paraphrase_semantic_match() -> None:
    """Semantic vector retriever retrieves 'User is learning Agentic AI.' when queried with 'What am I studying?'."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()
    settings = Settings(
        retrieval_vector_min_similarity=0.40,
        retrieval_top_k=3,
    )

    # 1. Save authoritative records to store
    mem_ai = await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=5,
    )
    mem_db = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    # 2. Index points in vector_index
    await vector_index.upsert_point(
        memory_id=mem_ai.id,
        vector=await embedding_client.embed_text(mem_ai.content),
        user_id="u1",
        memory_type=mem_ai.memory_type.value,
    )
    await vector_index.upsert_point(
        memory_id=mem_db.id,
        vector=await embedding_client.embed_text(mem_db.content),
        user_id="u1",
        memory_type=mem_db.memory_type.value,
    )

    retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    diagnostics = await retriever.retrieve_with_diagnostics(
        user_id="u1",
        query="What am I studying?",
    )

    assert diagnostics.retrieval_mode == "vector"
    assert len(diagnostics.selected_records) == 1
    assert diagnostics.selected_records[0].id == mem_ai.id
    assert diagnostics.selected_records[0].content == "User is learning Agentic AI."


@pytest.mark.asyncio
async def test_vector_retriever_unrelated_query_below_threshold_returns_empty() -> None:
    """Unrelated query ('What is the capital of France?') should yield similarity below min_similarity and return []."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()
    settings = Settings(retrieval_vector_min_similarity=0.50)

    mem_db = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
    )
    await vector_index.upsert_point(
        memory_id=mem_db.id,
        vector=await embedding_client.embed_text(mem_db.content),
        user_id="u1",
        memory_type=mem_db.memory_type.value,
    )

    retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    results = await retriever.retrieve(
        user_id="u1",
        query="What is the capital of France?",
    )

    assert results == []


@pytest.mark.asyncio
async def test_vector_retriever_skips_unindexed_memories() -> None:
    """Records present in store but absent in vector index are safely skipped without throwing exceptions."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()

    # Memory in store, but not in vector index
    await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
    )

    retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
    )

    results = await retriever.retrieve(user_id="u1", query="What am I studying?")
    assert results == []


@pytest.mark.asyncio
async def test_vector_retriever_user_isolation() -> None:
    """User A's memories must never be returned for User B's queries."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()

    mem_a = await store.save_memory(
        user_id="user_a",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
    )
    await vector_index.upsert_point(
        memory_id=mem_a.id,
        vector=await embedding_client.embed_text(mem_a.content),
        user_id="user_a",
        memory_type=mem_a.memory_type.value,
    )

    retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
    )

    results_b = await retriever.retrieve(user_id="user_b", query="What am I studying?")
    assert results_b == []
