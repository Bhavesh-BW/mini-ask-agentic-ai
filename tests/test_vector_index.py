"""Unit tests for VectorIndex abstraction, InMemoryVectorIndex, and Qdrant client."""

import pytest
import httpx
from unittest.mock import AsyncMock

from app.memory.vector_index import (
    InMemoryVectorIndex,
    QdrantMemoryIndex,
    VectorIndexConnectionError,
    VectorIndexError,
)


@pytest.mark.asyncio
async def test_in_memory_vector_index_lifecycle() -> None:
    """Test full lifecycle (ensure, upsert, search, deactivate, delete) in InMemoryVectorIndex."""
    index = InMemoryVectorIndex()
    assert await index.ensure_collection(dimension=4) is True

    # Upsert two points
    await index.upsert_point(
        memory_id="m1",
        vector=[1.0, 0.0, 0.0, 0.0],
        user_id="user1",
        memory_type="GOAL",
        is_active=True,
    )
    await index.upsert_point(
        memory_id="m2",
        vector=[0.0, 1.0, 0.0, 0.0],
        user_id="user1",
        memory_type="PREFERENCE",
        is_active=True,
    )
    await index.upsert_point(
        memory_id="m3",
        vector=[1.0, 0.0, 0.0, 0.0],
        user_id="user2",
        memory_type="GOAL",
        is_active=True,
    )

    # Search for user1 with vector close to m1
    hits = await index.search(
        query_vector=[1.0, 0.0, 0.0, 0.0],
        user_id="user1",
        min_similarity=0.50,
    )
    assert len(hits) == 1
    assert hits[0][0] == "m1"
    assert pytest.approx(hits[0][1], 0.001) == 1.0

    # Deactivate m1
    assert await index.deactivate_point("m1") is True
    hits_after = await index.search(
        query_vector=[1.0, 0.0, 0.0, 0.0],
        user_id="user1",
        min_similarity=0.50,
    )
    assert hits_after == []

    # Delete m2
    assert await index.delete_point("m2") is True
    assert "m2" not in index.points


@pytest.mark.asyncio
async def test_qdrant_memory_index_ensure_collection_creates_when_missing() -> None:
    """Qdrant client should issue PUT /collections when collection is 404."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False

    # First GET returns 404 (missing)
    mock_http.get.return_value = httpx.Response(
        status_code=404,
        request=httpx.Request("GET", "http://localhost:6333/collections/test_col"),
    )
    # PUT returns 200 (created)
    mock_http.put.return_value = httpx.Response(
        status_code=200,
        json={"result": True, "status": "ok"},
        request=httpx.Request("PUT", "http://localhost:6333/collections/test_col"),
    )

    index = QdrantMemoryIndex(
        url="http://localhost:6333",
        collection_name="test_col",
        http_client=mock_http,
    )

    result = await index.ensure_collection(dimension=768)
    assert result is True
    mock_http.put.assert_called_once()


@pytest.mark.asyncio
async def test_qdrant_memory_index_search_parses_hits() -> None:
    """Qdrant search parses points list and formats (memory_id, score) pairs."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False

    mock_resp = httpx.Response(
        status_code=200,
        json={
            "result": [
                {"id": "uuid-1", "score": 0.88, "payload": {"user_id": "u1"}},
                {"id": "uuid-2", "score": 0.65, "payload": {"user_id": "u1"}},
            ],
            "status": "ok",
        },
        request=httpx.Request("POST", "http://localhost:6333/collections/test_col/points/search"),
    )
    mock_http.post.return_value = mock_resp

    index = QdrantMemoryIndex(
        url="http://localhost:6333",
        collection_name="test_col",
        http_client=mock_http,
    )

    hits = await index.search(
        query_vector=[0.1] * 768,
        user_id="u1",
        limit=5,
        min_similarity=0.40,
    )

    assert len(hits) == 2
    assert hits[0] == ("uuid-1", 0.88)
    assert hits[1] == ("uuid-2", 0.65)


@pytest.mark.asyncio
async def test_qdrant_memory_index_connection_error() -> None:
    """Connection failure to Qdrant raises VectorIndexConnectionError."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False
    mock_http.post.side_effect = httpx.ConnectError("Connection refused")

    index = QdrantMemoryIndex(
        url="http://localhost:6333",
        http_client=mock_http,
    )

    with pytest.raises(VectorIndexConnectionError, match="Could not connect to Qdrant"):
        await index.search(query_vector=[0.1] * 768, user_id="u1")
