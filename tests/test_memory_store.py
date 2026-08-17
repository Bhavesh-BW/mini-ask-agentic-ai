"""Unit tests for the MemoryStore abstraction and InMemoryMemoryStore."""

import pytest

from app.memory.models import MemoryType
from app.memory.store import InMemoryMemoryStore


@pytest.mark.asyncio
async def test_save_and_retrieve_memories() -> None:
    """Test saving and retrieving active memories for a user."""
    store = InMemoryMemoryStore()

    mem1 = await store.save_memory(
        user_id="user_123",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
        confidence=1.0,
        source_conversation_id="conv-001",
    )

    mem2 = await store.save_memory(
        user_id="user_123",
        content="User is building mini-ask-agentic-ai.",
        memory_type=MemoryType.PROJECT,
        importance=4,
        confidence=0.9,
        source_conversation_id="conv-001",
    )

    memories = await store.get_active_memories(user_id="user_123")
    assert len(memories) == 2
    # Check ordering by importance
    assert memories[0].content == "User's name is Bhavesh."
    assert memories[1].content == "User is building mini-ask-agentic-ai."


@pytest.mark.asyncio
async def test_duplicate_detection_updates_existing_memory() -> None:
    """Test that saving an identical memory updates timestamp rather than duplicating."""
    store = InMemoryMemoryStore()

    mem1 = await store.save_memory(
        user_id="user_123",
        content="User prefers Python.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )

    # Save exact same memory again
    mem2 = await store.save_memory(
        user_id="user_123",
        content="User prefers Python.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    assert mem1.id == mem2.id
    assert mem2.importance == 4

    active = await store.get_active_memories(user_id="user_123")
    assert len(active) == 1


@pytest.mark.asyncio
async def test_user_profile_name_replacement() -> None:
    """Test that updating a name in USER_PROFILE deactivates the previous name memory."""
    store = InMemoryMemoryStore()

    await store.save_memory(
        user_id="user_123",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
    )

    await store.save_memory(
        user_id="user_123",
        content="User's name is Bhavesh Huse.",
        memory_type=MemoryType.USER_PROFILE,
    )

    active = await store.get_active_memories(user_id="user_123")
    assert len(active) == 1
    assert active[0].content == "User's name is Bhavesh Huse."


@pytest.mark.asyncio
async def test_user_partition_isolation() -> None:
    """Verify that memories belonging to user_A are completely isolated from user_B."""
    store = InMemoryMemoryStore()

    await store.save_memory(
        user_id="user_A",
        content="User A likes Docker.",
        memory_type=MemoryType.PREFERENCE,
    )
    await store.save_memory(
        user_id="user_B",
        content="User B likes Podman.",
        memory_type=MemoryType.PREFERENCE,
    )

    mems_a = await store.get_active_memories(user_id="user_A")
    mems_b = await store.get_active_memories(user_id="user_B")

    assert len(mems_a) == 1 and mems_a[0].content == "User A likes Docker."
    assert len(mems_b) == 1 and mems_b[0].content == "User B likes Podman."


@pytest.mark.asyncio
async def test_get_active_memories_all_users_and_filtered_user() -> None:
    """Verify get_active_memories returns all active records when user_id is None, and filters correctly when provided."""
    store = InMemoryMemoryStore()

    # User 1: 2 memories
    await store.save_memory(user_id="phase5-test", content="User likes Rust.", memory_type=MemoryType.PREFERENCE)
    await store.save_memory(user_id="phase5-test", content="User builds agents.", memory_type=MemoryType.PROJECT)

    # User 2: 1 memory
    await store.save_memory(user_id="phase41-test", content="User likes Python.", memory_type=MemoryType.PREFERENCE)

    # Inactive memory (should not be returned)
    mem_inactive = await store.save_memory(user_id="phase5-test", content="User old fact.", memory_type=MemoryType.FACT)
    await store.deactivate_memory(mem_inactive.id)

    # 1. No user_id => all active memories across all users (3 active)
    all_active = await store.get_active_memories(user_id=None, limit=100)
    assert len(all_active) == 3
    user_ids = {m.user_id for m in all_active}
    assert user_ids == {"phase5-test", "phase41-test"}

    # 2. Filtered user_id='phase5-test' => only 2 active memories for phase5-test
    phase5_active = await store.get_active_memories(user_id="phase5-test", limit=100)
    assert len(phase5_active) == 2
    assert all(m.user_id == "phase5-test" for m in phase5_active)

    # 3. Filtered user_id='phase41-test' => only 1 active memory for phase41-test
    phase41_active = await store.get_active_memories(user_id="phase41-test", limit=100)
    assert len(phase41_active) == 1
    assert phase41_active[0].user_id == "phase41-test"


@pytest.mark.asyncio
async def test_delete_and_clear_memories() -> None:
    """Test deleting single memory and clearing all memories for a user."""
    store = InMemoryMemoryStore()

    m1 = await store.save_memory("user_x", "Fact 1", MemoryType.FACT)
    m2 = await store.save_memory("user_x", "Fact 2", MemoryType.FACT)

    deleted = await store.delete_memory(m1.id)
    assert deleted is True

    remaining = await store.get_active_memories("user_x")
    assert len(remaining) == 1
    assert remaining[0].id == m2.id

    cleared_count = await store.clear_memories("user_x")
    assert cleared_count == 1
    assert await store.get_active_memories("user_x") == []
