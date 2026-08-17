"""Integration tests for the /api/v1/memories development/debug endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.memory.models import MemoryType
from app.memory.store import InMemoryMemoryStore


@pytest.mark.asyncio
async def test_memories_api_crud_flow() -> None:
    """Test listing, retrieving, deleting, and clearing memories via debug API."""
    # Ensure fresh in-memory store on app state
    memory_store = InMemoryMemoryStore()
    app.state.memory_store = memory_store

    # Seed test memories
    mem1 = await memory_store.save_memory(
        user_id="default_user",
        content="User's name is Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )
    mem2 = await memory_store.save_memory(
        user_id="default_user",
        content="User likes FastAPI.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. List memories
        resp = await client.get("/api/v1/memories")
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 2
        assert items[0]["content"] == "User's name is Bhavesh."

        # 2. Get single memory by ID
        resp_single = await client.get(f"/api/v1/memories/{mem1.id}")
        assert resp_single.status_code == 200
        assert resp_single.json()["content"] == "User's name is Bhavesh."

        # 3. Delete single memory
        del_resp = await client.delete(f"/api/v1/memories/{mem1.id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"

        # 4. Verify only mem2 remains
        resp_after = await client.get("/api/v1/memories")
        assert len(resp_after.json()) == 1
        assert resp_after.json()[0]["id"] == mem2.id

        # 5. Clear all memories
        clear_resp = await client.delete("/api/v1/memories")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["status"] == "cleared"

        # 6. Verify store is empty
        resp_empty = await client.get("/api/v1/memories")
        assert resp_empty.json() == []
