"""VectorIndex abstraction and Qdrant implementation for semantic memory vector indexing."""

import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import httpx

logger = logging.getLogger(__name__)


# ============================================================================
# Domain Exceptions
# ============================================================================


class VectorIndexError(Exception):
    """Base exception for vector index operations."""
    pass


class VectorIndexConnectionError(VectorIndexError):
    """Raised when unable to reach the vector database (Qdrant)."""
    pass


# ============================================================================
# VectorIndex Contract
# ============================================================================


class VectorIndex(ABC):
    """Abstract interface for semantic vector retrieval indexes."""

    @abstractmethod
    async def ensure_collection(self, dimension: int) -> bool:
        """Idempotently ensure the vector collection exists with the specified dimension and Cosine distance."""
        pass

    @abstractmethod
    async def upsert_point(
        self,
        memory_id: str,
        vector: List[float],
        user_id: str,
        memory_type: str,
        is_active: bool = True,
    ) -> bool:
        """Insert or update a memory point in the index."""
        pass

    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        user_id: str,
        limit: int = 10,
        min_similarity: float = 0.40,
    ) -> List[Tuple[str, float]]:
        """Search points by cosine similarity, filtered by user_id and is_active=True.

        Returns:
            List of (memory_id, similarity_score) tuples, ordered by similarity descending.
        """
        pass

    @abstractmethod
    async def deactivate_point(self, memory_id: str) -> bool:
        """Mark a memory point as inactive in the index."""
        pass

    @abstractmethod
    async def delete_point(self, memory_id: str) -> bool:
        """Permanently delete a memory point from the index."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the vector index backend is reachable and operational."""
        pass


# ============================================================================
# Concrete Qdrant Implementation (REST API via HTTPX)
# ============================================================================


class QdrantMemoryIndex(VectorIndex):
    """Production VectorIndex connecting to local or remote Qdrant REST API via HTTPX."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "mini_ask_memory",
        timeout: float = 10.0,
        api_key: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.timeout = timeout
        self.api_key = api_key
        self._http_client = http_client

    def _get_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client
        return httpx.AsyncClient(timeout=self.timeout)

    async def health_check(self) -> bool:
        """Probe Qdrant healthz endpoint."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            res = await client.get(f"{self.url}/healthz", timeout=self.timeout)
            return res.status_code == 200
        except Exception:
            return False
        finally:
            if should_close:
                await client.aclose()

    async def ensure_collection(self, dimension: int) -> bool:
        """Ensure collection exists in Qdrant; create with Cosine distance if absent."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            coll_url = f"{self.url}/collections/{self.collection_name}"
            res = await client.get(coll_url, headers=self._get_headers())

            if res.status_code == 200:
                logger.debug("Qdrant collection '%s' already exists.", self.collection_name)
                return True

            if res.status_code == 404:
                logger.info(
                    "Creating Qdrant collection '%s' (dimension=%d, distance=Cosine)...",
                    self.collection_name,
                    dimension,
                )
                payload = {
                    "vectors": {
                        "size": dimension,
                        "distance": "Cosine",
                    }
                }
                create_res = await client.put(
                    coll_url,
                    json=payload,
                    headers=self._get_headers(),
                )
                create_res.raise_for_status()
                logger.info("Successfully created Qdrant collection '%s'.", self.collection_name)
                return True

            res.raise_for_status()
            return True

        except httpx.ConnectError as exc:
            logger.error("Failed to connect to Qdrant at %s: %s", self.url, exc)
            raise VectorIndexConnectionError(
                f"Could not connect to Qdrant at {self.url}. Is the Qdrant container running?"
            ) from exc
        except Exception as exc:
            logger.error("Error ensuring Qdrant collection '%s': %s", self.collection_name, exc)
            raise VectorIndexError(f"Qdrant collection error: {exc}") from exc
        finally:
            if should_close:
                await client.aclose()

    async def upsert_point(
        self,
        memory_id: str,
        vector: List[float],
        user_id: str,
        memory_type: str,
        is_active: bool = True,
    ) -> bool:
        """Upsert a single memory vector point into Qdrant."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            points_url = f"{self.url}/collections/{self.collection_name}/points"
            payload = {
                "points": [
                    {
                        "id": memory_id,
                        "vector": vector,
                        "payload": {
                            "user_id": user_id,
                            "memory_type": memory_type,
                            "is_active": is_active,
                        },
                    }
                ]
            }
            res = await client.put(
                points_url,
                json=payload,
                headers=self._get_headers(),
            )
            res.raise_for_status()
            logger.debug("Successfully upserted point '%s' to Qdrant.", memory_id)
            return True

        except httpx.ConnectError as exc:
            logger.error("Failed to connect to Qdrant during upsert: %s", exc)
            raise VectorIndexConnectionError(f"Could not connect to Qdrant at {self.url}") from exc
        except Exception as exc:
            logger.error("Failed to upsert point '%s' to Qdrant: %s", memory_id, exc)
            raise VectorIndexError(f"Qdrant upsert failed: {exc}") from exc
        finally:
            if should_close:
                await client.aclose()

    async def search(
        self,
        query_vector: List[float],
        user_id: str,
        limit: int = 10,
        min_similarity: float = 0.40,
    ) -> List[Tuple[str, float]]:
        """Search Qdrant for active memories belonging to user_id."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            search_url = f"{self.url}/collections/{self.collection_name}/points/search"
            payload = {
                "vector": query_vector,
                "filter": {
                    "must": [
                        {"key": "user_id", "match": {"value": user_id}},
                        {"key": "is_active", "match": {"value": True}},
                    ]
                },
                "limit": limit,
                "score_threshold": min_similarity,
                "with_payload": True,
            }
            res = await client.post(
                search_url,
                json=payload,
                headers=self._get_headers(),
            )
            res.raise_for_status()
            data = res.json()
            results: List[Tuple[str, float]] = []

            for hit in data.get("result", []):
                point_id = str(hit["id"])
                score = float(hit["score"])
                results.append((point_id, score))

            logger.debug(
                "Qdrant search for user '%s': found %d candidates >= %.2f",
                user_id,
                len(results),
                min_similarity,
            )
            return results

        except httpx.ConnectError as exc:
            logger.error("Failed to connect to Qdrant during search: %s", exc)
            raise VectorIndexConnectionError(f"Could not connect to Qdrant at {self.url}") from exc
        except Exception as exc:
            logger.error("Qdrant search error: %s", exc)
            raise VectorIndexError(f"Qdrant search failed: {exc}") from exc
        finally:
            if should_close:
                await client.aclose()

    async def deactivate_point(self, memory_id: str) -> bool:
        """Mark point is_active=False in Qdrant payload."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            payload_url = f"{self.url}/collections/{self.collection_name}/points/payload"
            payload = {
                "points": [memory_id],
                "payload": {
                    "is_active": False,
                },
            }
            res = await client.post(
                payload_url,
                json=payload,
                headers=self._get_headers(),
            )
            res.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Could not deactivate point '%s' in Qdrant: %s", memory_id, exc)
            return False
        finally:
            if should_close:
                await client.aclose()

    async def delete_point(self, memory_id: str) -> bool:
        """Delete point from Qdrant."""
        client = await self._get_client()
        should_close = client is not self._http_client
        try:
            del_url = f"{self.url}/collections/{self.collection_name}/points/delete"
            payload = {"points": [memory_id]}
            res = await client.post(
                del_url,
                json=payload,
                headers=self._get_headers(),
            )
            res.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Could not delete point '%s' from Qdrant: %s", memory_id, exc)
            return False
        finally:
            if should_close:
                await client.aclose()


# ============================================================================
# In-Memory Mock Vector Index (Unit Testing)
# ============================================================================


class InMemoryVectorIndex(VectorIndex):
    """In-memory cosine similarity vector index for unit testing without live Qdrant."""

    def __init__(self) -> None:
        self.points: Dict[str, Dict[str, Any]] = {}
        self.dimension: Optional[int] = None
        self.is_healthy: bool = True

    async def health_check(self) -> bool:
        return self.is_healthy

    async def ensure_collection(self, dimension: int) -> bool:
        if not self.is_healthy:
            raise VectorIndexConnectionError("In-memory vector index is simulated offline.")
        self.dimension = dimension
        return True

    async def upsert_point(
        self,
        memory_id: str,
        vector: List[float],
        user_id: str,
        memory_type: str,
        is_active: bool = True,
    ) -> bool:
        if not self.is_healthy:
            raise VectorIndexConnectionError("In-memory vector index is simulated offline.")
        self.points[memory_id] = {
            "vector": vector,
            "user_id": user_id,
            "memory_type": memory_type,
            "is_active": is_active,
        }
        return True

    async def search(
        self,
        query_vector: List[float],
        user_id: str,
        limit: int = 10,
        min_similarity: float = 0.40,
    ) -> List[Tuple[str, float]]:
        if not self.is_healthy:
            raise VectorIndexConnectionError("In-memory vector index is simulated offline.")

        scored: List[Tuple[str, float]] = []
        for pid, data in self.points.items():
            if data["user_id"] != user_id or not data["is_active"]:
                continue

            v = data["vector"]
            # Cosine similarity
            dot = sum(a * b for a, b in zip(query_vector, v))
            norm1 = math.sqrt(sum(a * a for a in query_vector))
            norm2 = math.sqrt(sum(b * b for b in v))
            sim = dot / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0

            if sim >= min_similarity:
                scored.append((pid, round(sim, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    async def deactivate_point(self, memory_id: str) -> bool:
        if memory_id in self.points:
            self.points[memory_id]["is_active"] = False
            return True
        return False

    async def delete_point(self, memory_id: str) -> bool:
        if memory_id in self.points:
            del self.points[memory_id]
            return True
        return False
