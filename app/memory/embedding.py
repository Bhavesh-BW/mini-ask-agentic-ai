"""EmbeddingClient abstraction, Ollama implementation, and test fakes."""

import hashlib
import logging
import math
from abc import ABC, abstractmethod
from typing import List, Optional
import httpx

logger = logging.getLogger(__name__)


# ============================================================================
# Domain Exceptions
# ============================================================================


class EmbeddingError(Exception):
    """Base exception for embedding operations."""
    pass


class EmbeddingConnectionError(EmbeddingError):
    """Raised when unable to reach the embedding server."""
    pass


class EmbeddingModelNotFoundError(EmbeddingError):
    """Raised when the specified embedding model is missing on the server."""
    pass


class EmbeddingTimeoutError(EmbeddingError):
    """Raised when embedding generation times out."""
    pass


# ============================================================================
# EmbeddingClient Abstraction
# ============================================================================


class EmbeddingClient(ABC):
    """Abstract Base Class defining the contract for generating dense text embeddings."""

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Generate a dense vector embedding for a single string.

        Args:
            text: Input string to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate dense vector embeddings for a list of strings.

        Args:
            texts: List of input strings.

        Returns:
            List of embedding vectors.
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the embedding model identifier."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> Optional[int]:
        """Return the vector dimensionality if known/validated, else None."""
        pass

    @abstractmethod
    async def validate_connection(self) -> int:
        """Probe the embedding backend, validate connection, and return the true vector dimension."""
        pass


# ============================================================================
# Ollama Embedding Client
# ============================================================================


class OllamaEmbeddingClient(EmbeddingClient):
    """Concrete EmbeddingClient calling local or remote Ollama REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout: float = 30.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        """Initialize the Ollama embedding client.

        Args:
            base_url: Ollama base URL (e.g. http://localhost:11434).
            model: Embedding model name (e.g. nomic-embed-text).
            timeout: HTTP request timeout in seconds.
            http_client: Optional shared httpx.AsyncClient.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._http_client = http_client
        self._validated_dimension: Optional[int] = None

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def dimension(self) -> Optional[int]:
        return self._validated_dimension

    async def _get_client(self) -> httpx.AsyncClient:
        """Return the active HTTP client or create a temporary one."""
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client
        return httpx.AsyncClient(timeout=self.timeout)

    async def embed_text(self, text: str) -> List[float]:
        """Call Ollama embedding endpoint for a single string."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot generate embedding for empty text.")

        client = await self._get_client()
        should_close = client is not self._http_client

        try:
            url = f"{self.base_url}/api/embeddings"
            payload = {
                "model": self.model,
                "prompt": text.strip(),
            }
            logger.debug("Calling Ollama embedding endpoint: %s (model=%s)", url, self.model)

            response = await client.post(url, json=payload, timeout=self.timeout)

            if response.status_code == 404:
                raise EmbeddingModelNotFoundError(
                    f"Embedding model '{self.model}' not found on Ollama server at {self.base_url}. "
                    f"Please pull it with 'ollama pull {self.model}'."
                )

            response.raise_for_status()
            data = response.json()

            if "embedding" not in data or not isinstance(data["embedding"], list):
                raise EmbeddingError(f"Unexpected Ollama embedding response structure: {data}")

            embedding: List[float] = [float(v) for v in data["embedding"]]

            # Dynamically validate and record dimensionality
            if self._validated_dimension is None:
                self._validated_dimension = len(embedding)
                logger.info(
                    "Validated embedding dimension for model '%s': %d dimensions",
                    self.model,
                    self._validated_dimension,
                )
            elif len(embedding) != self._validated_dimension:
                logger.warning(
                    "Dimension mismatch: expected %d, got %d",
                    self._validated_dimension,
                    len(embedding),
                )

            return embedding

        except httpx.ConnectError as exc:
            logger.error("Failed to connect to Ollama embedding server at %s: %s", self.base_url, exc)
            raise EmbeddingConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Is Ollama running?"
            ) from exc

        except httpx.TimeoutException as exc:
            logger.error("Timeout waiting for Ollama embedding after %.1fs: %s", self.timeout, exc)
            raise EmbeddingTimeoutError(
                f"Embedding request to Ollama timed out after {self.timeout}s."
            ) from exc

        except httpx.HTTPStatusError as exc:
            logger.error("HTTP error from Ollama embedding: %s", exc)
            raise EmbeddingError(f"HTTP error from Ollama embedding endpoint: {exc}") from exc

        finally:
            if should_close:
                await client.aclose()

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of text strings."""
        results: List[List[float]] = []
        for text in texts:
            emb = await self.embed_text(text)
            results.append(emb)
        return results

    async def validate_connection(self) -> int:
        """Probe the server by embedding a test token and return the true dimension."""
        emb = await self.embed_text("probe")
        self._validated_dimension = len(emb)
        return self._validated_dimension


# ============================================================================
# Deterministic Test Mock Client
# ============================================================================


class MockEmbeddingClient(EmbeddingClient):
    """Deterministic in-memory embedding client for tests (zero Ollama dependency)."""

    def __init__(self, dimension: int = 768, model_name: str = "mock-embed") -> None:
        self._dim = dimension
        self._model = model_name

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> Optional[int]:
        return self._dim

    async def embed_text(self, text: str) -> List[float]:
        """Generate a deterministic unit vector based on text token hashing."""
        clean = text.lower().strip()
        vec = [0.0] * self._dim

        # Deterministic hashing into dimensions
        for i, word in enumerate(clean.split()):
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            pos = h % self._dim
            vec[pos] += 1.0 / (i + 1)

        # Normalize to unit length (L2 norm)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0

        return vec

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [await self.embed_text(t) for t in texts]

    async def validate_connection(self) -> int:
        return self._dim
