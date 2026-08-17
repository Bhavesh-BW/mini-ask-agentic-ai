"""Unit tests for the MemoryService orchestration layer."""

import pytest
from unittest.mock import AsyncMock

from app.memory.extractor import MemoryExtractor
from app.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    MemoryType,
    ReconciliationAction,
    ReconciliationDecision,
)
from app.memory.reconciler import MemoryReconciler
from app.memory.service import MemoryService
from app.memory.store import InMemoryMemoryStore


class FakeExtractor(MemoryExtractor):
    """Test fake for MemoryExtractor."""

    def __init__(self, candidates: list[MemoryCandidate]) -> None:
        self.candidates = candidates
        self.extract_mock = AsyncMock(return_value=candidates)

    async def extract_memories(self, user_message: str, assistant_response: str) -> list[MemoryCandidate]:
        return await self.extract_mock(user_message=user_message, assistant_response=assistant_response)


class FakeReconciler(MemoryReconciler):
    """Test fake for MemoryReconciler."""

    def __init__(self, decision: ReconciliationDecision) -> None:
        self.decision = decision
        self.reconcile_mock = AsyncMock(return_value=decision)

    async def reconcile(self, candidate: MemoryCandidate, existing_memories: list[MemoryRecord]) -> ReconciliationDecision:
        return await self.reconcile_mock(candidate=candidate, existing_memories=existing_memories)


@pytest.mark.asyncio
async def test_process_turn_fast_path_empty_category_zero_reconciler_calls() -> None:
    """When category is empty, MemoryService saves directly without calling reconciler."""
    store = InMemoryMemoryStore()
    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="User is learning Agentic AI.",
                memory_type=MemoryType.GOAL,
                importance=4,
            )
        ]
    )
    reconciler = FakeReconciler(decision=ReconciliationDecision(action=ReconciliationAction.ADD))
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="I want to learn Agentic AI.",
        assistant_response="Great goal!",
    )

    assert len(saved) == 1
    assert saved[0].content == "User is learning Agentic AI."
    # Fast path: reconciler was NOT called because category was empty
    reconciler.reconcile_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_turn_fast_path_exact_normalized_match_zero_reconciler_calls() -> None:
    """When an exact normalized match exists, MemoryService touches memory without calling reconciler."""
    store = InMemoryMemoryStore()
    existing_mem = await store.save_memory(
        user_id="u1",
        content="User prefers Python.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="user prefers python.",  # exact normalized match
                memory_type=MemoryType.PREFERENCE,
                importance=4,
            )
        ]
    )
    reconciler = FakeReconciler(decision=ReconciliationDecision(action=ReconciliationAction.NOOP))
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="I prefer Python.",
        assistant_response="Python is noted.",
    )

    assert len(saved) == 1
    assert saved[0].id == existing_mem.id
    assert saved[0].importance == 4
    # Fast path: reconciler was NOT called because exact normalized match was found
    reconciler.reconcile_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_turn_semantic_noop_touches_memory() -> None:
    """When reconciler decides NOOP, MemoryService touches existing memory without creating duplicates."""
    store = InMemoryMemoryStore()
    existing_mem = await store.save_memory(
        user_id="u1",
        content="User is learning Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=3,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="The user's goal is to learn about Agentic AI.",
                memory_type=MemoryType.GOAL,
                importance=5,
            )
        ]
    )
    reconciler = FakeReconciler(
        decision=ReconciliationDecision(
            action=ReconciliationAction.NOOP,
            target_id=existing_mem.id,
            reason="Semantic paraphrase of existing goal",
        )
    )
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="My goal is learning about Agentic AI.",
        assistant_response="Awesome!",
    )

    assert len(saved) == 1
    assert saved[0].id == existing_mem.id
    assert saved[0].importance == 5

    # Store must still contain only 1 active memory
    active = await store.get_active_memories(user_id="u1")
    assert len(active) == 1
    assert active[0].id == existing_mem.id


@pytest.mark.asyncio
async def test_process_turn_semantic_update_deactivates_and_replaces() -> None:
    """When reconciler decides UPDATE, old memory is deactivated and new memory is persisted."""
    store = InMemoryMemoryStore()
    old_mem = await store.save_memory(
        user_id="u1",
        content="User prefers PostgreSQL.",
        memory_type=MemoryType.PREFERENCE,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="User prefers SQLite for local storage.",
                memory_type=MemoryType.PREFERENCE,
            )
        ]
    )
    reconciler = FakeReconciler(
        decision=ReconciliationDecision(
            action=ReconciliationAction.UPDATE,
            target_id=old_mem.id,
            updated_content="User prefers SQLite for local storage.",
            reason="Database preference updated",
        )
    )
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="I switched from PostgreSQL to SQLite.",
        assistant_response="Got it.",
    )

    assert len(saved) == 1
    assert saved[0].content == "User prefers SQLite for local storage."

    # Check active memories: only new memory is active
    active = await store.get_active_memories(user_id="u1")
    assert len(active) == 1
    assert active[0].content == "User prefers SQLite for local storage."

    # Old memory is deactivated
    old_record = await store.get_memory_by_id(old_mem.id)
    assert old_record is not None
    assert old_record.is_active is False


@pytest.mark.asyncio
async def test_user_profile_name_update_bhavesh_to_rahul() -> None:
    """Regression Test: Changing name from Bhavesh to Rahul deactivates old and sets clean new active name."""
    store = InMemoryMemoryStore()
    old_record = await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="User's name is Rahul.",
                memory_type=MemoryType.USER_PROFILE,
                importance=5,
            )
        ]
    )
    reconciler = FakeReconciler(
        decision=ReconciliationDecision(
            action=ReconciliationAction.UPDATE,
            target_id=old_record.id,
            updated_content="User's name is Rahul.",
            reason="Name change from Bhavesh to Rahul",
        )
    )
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="Actually my name is Rahul, not Bhavesh.",
        assistant_response="Understood, Rahul.",
    )

    assert len(saved) == 1
    assert saved[0].content == "User's name is Rahul."

    # Verify old Bhavesh record is inactive
    old_fetched = await store.get_memory_by_id(old_record.id)
    assert old_fetched is not None
    assert old_fetched.is_active is False

    # Verify only ONE active record exists in USER_PROFILE
    active = await store.get_active_memories(user_id="u1", memory_type=MemoryType.USER_PROFILE)
    assert len(active) == 1
    assert active[0].content == "User's name is Rahul."
    assert active[0].is_active is True


@pytest.mark.asyncio
async def test_user_profile_name_update_cleans_meta_commentary() -> None:
    """Regression Test: Reconciler returning meta-commentary is cleaned to direct declarative fact."""
    store = InMemoryMemoryStore()
    old_record = await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="User's name is Rahul.",
                memory_type=MemoryType.USER_PROFILE,
            )
        ]
    )
    reconciler = FakeReconciler(
        decision=ReconciliationDecision(
            action=ReconciliationAction.UPDATE,
            target_id=old_record.id,
            updated_content="User previously told you their name was Bhavesh, but that was incorrect and their name is Rahul.",
            reason="Name correction",
        )
    )
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="My name is Rahul.",
        assistant_response="Nice to meet you Rahul.",
    )

    assert len(saved) == 1
    # Must be clean factual statement, NOT conversational meta-commentary
    assert saved[0].content == "User's name is Rahul."
    assert "previously" not in saved[0].content


@pytest.mark.asyncio
async def test_user_profile_same_name_paraphrase_results_in_noop() -> None:
    """Regression Test: Paraphrase stating the same name results in NOOP with no new records."""
    store = InMemoryMemoryStore()
    name_record = await store.save_memory(
        user_id="u1",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=4,
    )

    extractor = FakeExtractor(
        candidates=[
            MemoryCandidate(
                content="The user's name is Bhavesh.",
                memory_type=MemoryType.USER_PROFILE,
                importance=5,
            )
        ]
    )
    reconciler = FakeReconciler(
        decision=ReconciliationDecision(
            action=ReconciliationAction.NOOP,
            target_id=name_record.id,
            reason="Same name statement",
        )
    )
    service = MemoryService(store=store, extractor=extractor, reconciler=reconciler)

    saved = await service.process_turn(
        user_id="u1",
        conversation_id="c1",
        user_message="Remember, my name is Bhavesh.",
        assistant_response="Yes, I remember.",
    )

    assert len(saved) == 1
    assert saved[0].id == name_record.id
    assert saved[0].importance == 5

    active = await store.get_active_memories(user_id="u1", memory_type=MemoryType.USER_PROFILE)
    assert len(active) == 1
    assert active[0].content == "User's name is Bhavesh."
