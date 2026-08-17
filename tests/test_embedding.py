"""Unit tests for EmbeddingClient abstraction and Ollama/Mock implementations."""

import pytest
import httpx
from unittest.mock import AsyncMock

from app.memory.embedding import (
    EmbeddingConnectionError,
    EmbeddingError,
    EmbeddingModelNotFoundError,
    EmbeddingTimeoutError,
    MockEmbeddingClient,
    OllamaEmbeddingClient,
)


@pytest.mark.asyncio
async def test_mock_embedding_client_properties_and_normalization() -> None:
    """Mock client should produce normalized unit vectors with expected dimensions."""
    client = MockEmbeddingClient(dimension=128, model_name="test-mock")
    assert client.model_name == "test-mock"
    assert client.dimension == 128

    vec1 = await client.embed_text("User is learning Agentic AI.")
    assert len(vec1) == 128

    # Check unit norm (length ~ 1.0)
    norm = sum(v * v for v in vec1)
    assert pytest.approx(norm, 0.001) == 1.0


@pytest.mark.asyncio
async def test_mock_embedding_client_batch() -> None:
    """Mock client batch embedding should return a vector for each input text."""
    client = MockEmbeddingClient(dimension=64)
    texts = ["apple", "banana", "orange"]
    batch = await client.embed_batch(texts)
    assert len(batch) == 3
    assert all(len(v) == 64 for v in batch)


@pytest.mark.asyncio
async def test_ollama_embedding_client_success() -> None:
    """Ollama client parses embedding array and dynamically records validated dimension."""
    mock_resp = httpx.Response(
        status_code=200,
        json={"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]},
        request=httpx.Request("POST", "http://localhost:11434/api/embeddings"),
    )
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False
    mock_http.post = AsyncMock(return_value=mock_resp)

    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        model="nomic-embed-text",
        http_client=mock_http,
    )

    vec = await client.embed_text("Hello world")
    assert vec == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert client.dimension == 5


@pytest.mark.asyncio
async def test_ollama_embedding_client_empty_text_raises_error() -> None:
    """Empty text should raise an EmbeddingError without calling HTTP."""
    client = OllamaEmbeddingClient()
    with pytest.raises(EmbeddingError, match="Cannot generate embedding for empty text"):
        await client.embed_text("   ")


@pytest.mark.asyncio
async def test_ollama_embedding_client_model_not_found() -> None:
    """HTTP 404 from Ollama should raise EmbeddingModelNotFoundError."""
    mock_resp = httpx.Response(
        status_code=404,
        text="model not found",
        request=httpx.Request("POST", "http://localhost:11434/api/embeddings"),
    )
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False
    mock_http.post = AsyncMock(return_value=mock_resp)

    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        model="missing-model",
        http_client=mock_http,
    )

    with pytest.raises(EmbeddingModelNotFoundError, match="Embedding model 'missing-model' not found"):
        await client.embed_text("test")


@pytest.mark.asyncio
async def test_ollama_embedding_client_connection_error() -> None:
    """Connection failure to Ollama should raise EmbeddingConnectionError."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False
    mock_http.post = AsyncMock(side_effect=httpx.ConnectError("Failed to connect"))

    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        http_client=mock_http,
    )

    with pytest.raises(EmbeddingConnectionError, match="Could not connect to Ollama"):
        await client.embed_text("test")


@pytest.mark.asyncio
async def test_ollama_embedding_client_timeout_error() -> None:
    """HTTP timeout should raise EmbeddingTimeoutError."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.is_closed = False
    mock_http.post = AsyncMock(side_effect=httpx.TimeoutException("Read timed out"))

    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        timeout=5.0,
        http_client=mock_http,
    )

    with pytest.raises(EmbeddingTimeoutError, match="timed out after 5.0s"):
        await client.embed_text("test")
