"""Unit tests for HybridMemoryRetriever (lexical FTS + Qdrant vector combination with fallback)."""

import pytest
from unittest.mock import AsyncMock

from app.config import Settings
from app.memory.embedding import EmbeddingConnectionError
from app.memory.models import MemoryType
from app.memory.retriever import (
    HybridMemoryRetriever,
    InMemoryMemoryRetriever,
    VectorMemoryRetriever,
)
from app.memory.store import InMemoryMemoryStore
from app.memory.vector_index import InMemoryVectorIndex, VectorIndexConnectionError
from tests.test_vector_retriever import SemanticMockEmbeddingClient


@pytest.mark.asyncio
async def test_hybrid_retriever_combines_vector_and_lexical_scores() -> None:
    """Hybrid retriever computes weighted composite score from lexical FTS and vector similarity."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    embedding_client = SemanticMockEmbeddingClient()
    settings = Settings(
        retrieval_min_score=0.20,
        retrieval_hybrid_weight_vector=0.50,
        retrieval_hybrid_weight_lexical=0.25,
        retrieval_weight_importance=0.15,
        retrieval_weight_recency=0.10,
    )

    mem_ai = await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=5,
    )
    await vector_index.upsert_point(
        memory_id=mem_ai.id,
        vector=await embedding_client.embed_text(mem_ai.content),
        user_id="u1",
        memory_type=mem_ai.memory_type.value,
    )

    det_retriever = InMemoryMemoryRetriever(store=store, settings=settings)
    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    hybrid = HybridMemoryRetriever(
        deterministic_retriever=det_retriever,
        vector_retriever=vec_retriever,
        settings=settings,
    )

    # Query with semantic paraphrase: "What am I studying?"
    diag = await hybrid.retrieve_with_diagnostics(user_id="u1", query="What am I studying?")

    assert diag.retrieval_mode == "hybrid"
    assert len(diag.selected_records) == 1
    assert diag.selected_records[0].id == mem_ai.id
    assert diag.scored_candidates[0].breakdown.vector_score == 1.0


@pytest.mark.asyncio
async def test_hybrid_retriever_automatic_fallback_on_embedding_failure() -> None:
    """When embedding client fails (e.g. Ollama offline), hybrid retriever falls back 100% to deterministic lexical search."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    failing_client = AsyncMock()
    failing_client.embed_text.side_effect = EmbeddingConnectionError("Could not connect to Ollama")
    failing_client.model_name = "failing-model"

    settings = Settings(retrieval_min_score=0.20)

    # Store memory that has keyword match
    mem_db = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL for databases.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    det_retriever = InMemoryMemoryRetriever(store=store, settings=settings)
    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=failing_client,
        store=store,
        settings=settings,
    )

    hybrid = HybridMemoryRetriever(
        deterministic_retriever=det_retriever,
        vector_retriever=vec_retriever,
        settings=settings,
    )

    # Query with direct keyword: "Which database should I use?"
    diag = await hybrid.retrieve_with_diagnostics(user_id="u1", query="Which database should I use?")

    assert len(diag.selected_records) == 1
    assert diag.selected_records[0].id == mem_db.id
    assert diag.selected_records[0].content == "User prefers PostgreSQL for databases."


@pytest.mark.asyncio
async def test_hybrid_retriever_automatic_fallback_on_vector_index_failure() -> None:
    """When Qdrant vector index fails, hybrid retriever falls back seamlessly to deterministic search."""
    store = InMemoryMemoryStore()
    vector_index = InMemoryVectorIndex()
    vector_index.is_healthy = False  # Simulate Qdrant outage
    embedding_client = SemanticMockEmbeddingClient()

    settings = Settings(retrieval_min_score=0.20)

    mem_db = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL for databases.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    det_retriever = InMemoryMemoryRetriever(store=store, settings=settings)
    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    hybrid = HybridMemoryRetriever(
        deterministic_retriever=det_retriever,
        vector_retriever=vec_retriever,
        settings=settings,
    )

    diag = await hybrid.retrieve_with_diagnostics(user_id="u1", query="Which database should I use?")

    assert len(diag.selected_records) == 1
    assert diag.selected_records[0].id == mem_db.id
