"""Unit tests for the MemoryRetriever abstraction and deterministic ranking logic."""

from datetime import datetime, timedelta, timezone
import pytest

from app.config import Settings
from app.memory.models import MemoryType
from app.memory.retriever import (
    InMemoryMemoryRetriever,
    calculate_recency_score,
    calculate_token_text_score,
    is_broad_identity_query,
)
from app.memory.store import InMemoryMemoryStore


@pytest.fixture
def custom_settings() -> Settings:
    """Provide deterministic settings for retriever tests."""
    return Settings(
        retrieval_top_k=3,
        retrieval_min_score=0.20,
        retrieval_weight_text=0.50,
        retrieval_weight_profile=0.20,
        retrieval_weight_importance=0.15,
        retrieval_weight_recency=0.15,
        retrieval_recency_decay_lambda=0.05,
    )


def test_is_broad_identity_query() -> None:
    """Test detection of broad self-introduction/identity queries vs specific queries."""
    assert is_broad_identity_query("Who am I?") is True
    assert is_broad_identity_query("Tell me about me.") is True
    assert is_broad_identity_query("Tell me about myself.") is True
    assert is_broad_identity_query("What do you know about me?") is True
    assert is_broad_identity_query("Do you remember me?") is True

    # Specific attribute queries are NOT broad identity queries
    assert is_broad_identity_query("What is my name?") is False
    assert is_broad_identity_query("What is my favorite movie?") is False
    assert is_broad_identity_query("What is my phone number?") is False
    assert is_broad_identity_query("Explain quicksort in Python.") is False
    assert is_broad_identity_query("What is the capital of France?") is False
    assert is_broad_identity_query("How do Docker containers work?") is False


def test_calculate_token_text_score() -> None:
    """Test token overlap scoring between query and memory content."""
    score1 = calculate_token_text_score(
        query="Tell me about Agentic AI",
        content="User is learning Agentic AI.",
    )
    assert score1 >= 0.8

    score2 = calculate_token_text_score(
        query="What is the capital of France?",
        content="User prefers Python for backend.",
    )
    assert score2 == 0.0


def test_calculate_recency_score() -> None:
    """Test exponential recency decay calculation."""
    now = datetime.now(timezone.utc)
    fresh_score = calculate_recency_score(now, decay_lambda=0.05)
    assert fresh_score >= 0.99

    old_time = now - timedelta(days=30)
    old_score = calculate_recency_score(old_time, decay_lambda=0.05)
    assert old_score < 0.30
    assert old_score > 0.0


@pytest.mark.asyncio
async def test_retriever_ranks_keyword_matching_memory_first(custom_settings: Settings) -> None:
    """Query about 'databases' should rank database preference higher than unrelated goals."""
    store = InMemoryMemoryStore()
    mem_db = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL for relational databases.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )
    mem_goal = await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=4,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    results = await retriever.retrieve(user_id="u1", query="Which database should I use?")

    assert len(results) >= 1
    assert results[0].id == mem_db.id


@pytest.mark.asyncio
async def test_retriever_query_name_returns_name_memory_as_top1(custom_settings: Settings) -> None:
    """When query asks 'What is my name?', name memory has strong text relevance + profile boost and is #1."""
    store = InMemoryMemoryStore()
    mem_name = await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )
    mem_docker = await store.save_memory(
        user_id="u1",
        content="User prefers Docker for containers.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    diagnostics = await retriever.retrieve_with_diagnostics(user_id="u1", query="What is my name?")

    assert len(diagnostics.selected_records) == 1
    assert diagnostics.selected_records[0].id == mem_name.id

    # Check breakdown
    scored_name = next(s for s in diagnostics.scored_candidates if s.record.id == mem_name.id)
    assert scored_name.breakdown.text_score > 0.0
    assert scored_name.breakdown.profile_score == 1.0
    assert scored_name.final_score >= custom_settings.retrieval_min_score


@pytest.mark.asyncio
async def test_retriever_query_movie_returns_empty_when_no_movie_memory_exists(custom_settings: Settings) -> None:
    """Regression Test: 'What is my favorite movie?' must return [] and NOT leak unrelated profile memories."""
    store = InMemoryMemoryStore()
    await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )
    await store.save_memory(
        user_id="u1",
        content="User is interested in Computer Vision.",
        memory_type=MemoryType.USER_PROFILE,
        importance=4,
    )
    await store.save_memory(
        user_id="u1",
        content="User prefers Python for backend.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    diagnostics = await retriever.retrieve_with_diagnostics(
        user_id="u1",
        query="What is my favorite movie?",
    )

    # Must NOT select any memories because none have text relevance to movie
    assert diagnostics.selected_records == []

    # Verify all candidates have final_score = 0.0 (gated)
    for scored in diagnostics.scored_candidates:
        assert scored.final_score == 0.0
        assert scored.breakdown.text_score == 0.0
        assert scored.breakdown.profile_score == 0.0


@pytest.mark.asyncio
async def test_retriever_broad_identity_query_retrieves_profile_memories(custom_settings: Settings) -> None:
    """When query is broad identity inquiry ('Who am I?'), USER_PROFILE memories are retrieved."""
    store = InMemoryMemoryStore()
    mem_name = await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    diagnostics = await retriever.retrieve_with_diagnostics(user_id="u1", query="Who am I?")

    assert len(diagnostics.selected_records) == 1
    assert diagnostics.selected_records[0].id == mem_name.id


@pytest.mark.asyncio
async def test_retriever_zero_relevant_memories_returns_empty_list(custom_settings: Settings) -> None:
    """When stored memories exist but query is completely unrelated, NO memories are returned."""
    store = InMemoryMemoryStore()
    await store.save_memory(
        user_id="u1",
        content="User prefers Python.",
        memory_type=MemoryType.PREFERENCE,
        importance=5,
    )
    await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=5,
    )
    await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    results = await retriever.retrieve(
        user_id="u1",
        query="What is the capital of France?",
    )

    # Completely unrelated query must return empty list (unrelated memories are not leaked)
    assert results == []


@pytest.mark.asyncio
async def test_retriever_diagnostics_breakdown(custom_settings: Settings) -> None:
    """Verify diagnostics object exposes total candidates, scored breakdown, and selected records."""
    store = InMemoryMemoryStore()
    mem1 = await store.save_memory(
        user_id="u1",
        content="User prefers Docker for deployments.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    retriever = InMemoryMemoryRetriever(store=store, settings=custom_settings)
    diag = await retriever.retrieve_with_diagnostics(
        user_id="u1",
        query="How should I deploy using Docker?",
    )

    assert diag.query == "How should I deploy using Docker?"
    assert diag.total_candidates == 1
    assert len(diag.scored_candidates) == 1
    assert diag.scored_candidates[0].breakdown.text_score > 0.0
    assert diag.scored_candidates[0].final_score >= custom_settings.retrieval_min_score
    assert len(diag.selected_records) == 1
