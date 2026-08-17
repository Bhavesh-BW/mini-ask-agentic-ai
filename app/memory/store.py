"""Persistent MemoryStore abstraction and implementations (InMemory and PostgreSQL).

PostgreSQL serves as the authoritative source of truth for persistent memory records.
"""

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import asyncpg

from app.memory.models import MemoryRecord, MemoryType
from app.memory.normalizer import normalize_memory_text

logger = logging.getLogger(__name__)


class MemoryStore(ABC):
    """Abstract interface for long-term persistent memory storage."""

    @abstractmethod
    async def save_memory(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: int = 3,
        confidence: float = 1.0,
        source_conversation_id: Optional[str] = None,
        normalized_content: Optional[str] = None,
    ) -> MemoryRecord:
        """Create or update a memory record in persistent storage."""
        pass

    @abstractmethod
    async def get_active_memories(
        self,
        user_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 20,
    ) -> List[MemoryRecord]:
        """Retrieve active memories for a given user or all users if user_id is None, ordered by importance and recency."""
        pass

    @abstractmethod
    async def get_memory_by_id(self, memory_id: str) -> Optional[MemoryRecord]:
        """Retrieve a specific memory by its unique ID."""
        pass

    @abstractmethod
    async def touch_memory(
        self,
        memory_id: str,
        importance: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> Optional[MemoryRecord]:
        """Touch an existing memory to refresh its updated_at timestamp and optionally importance."""
        pass

    @abstractmethod
    async def deactivate_memory(self, memory_id: str) -> bool:
        """Deactivate a superseded or contradicted memory."""
        pass

    @abstractmethod
    async def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        is_active: Optional[bool] = None,
        importance: Optional[int] = None,
        normalized_content: Optional[str] = None,
    ) -> Optional[MemoryRecord]:
        """Update an existing memory record."""
        pass

    @abstractmethod
    async def delete_memory(self, memory_id: str) -> bool:
        """Permanently delete a memory record."""
        pass

    @abstractmethod
    async def clear_memories(self, user_id: str) -> int:
        """Clear all memories belonging to a specific user."""
        pass


class InMemoryMemoryStore(MemoryStore):
    """In-memory implementation of MemoryStore for testing and offline fallback."""

    def __init__(self) -> None:
        """Initialize an empty in-memory store."""
        self._records: Dict[str, MemoryRecord] = {}

    async def save_memory(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: int = 3,
        confidence: float = 1.0,
        source_conversation_id: Optional[str] = None,
        normalized_content: Optional[str] = None,
    ) -> MemoryRecord:
        """Save a candidate memory with duplicate check and single-value replacement fallback."""
        cleaned_content = content.strip()
        norm = normalized_content or normalize_memory_text(cleaned_content)
        now = datetime.now(timezone.utc)

        # 1. Exact Duplicate Detection fallback
        for record in self._records.values():
            if (
                record.user_id == user_id
                and record.is_active
                and record.memory_type == memory_type
                and (
                    record.content.lower() == cleaned_content.lower()
                    or (record.normalized_content and record.normalized_content == norm)
                )
            ):
                record.updated_at = now
                record.importance = max(record.importance, importance)
                record.confidence = max(record.confidence, confidence)
                return record

        # 2. Legacy Single-Value Profile Replacement fallback
        if memory_type == MemoryType.USER_PROFILE:
            for record in self._records.values():
                if record.user_id == user_id and record.is_active and record.memory_type == MemoryType.USER_PROFILE:
                    if "name is" in record.content.lower() and "name is" in cleaned_content.lower():
                        record.is_active = False
                        record.updated_at = now

        new_record = MemoryRecord(
            id=str(uuid.uuid4()),
            user_id=user_id,
            content=cleaned_content,
            normalized_content=norm,
            memory_type=memory_type,
            importance=importance,
            confidence=confidence,
            source_conversation_id=source_conversation_id,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        self._records[new_record.id] = new_record
        logger.debug("Saved in-memory memory [%s]: %s", memory_type.value, cleaned_content)
        return new_record

    async def get_active_memories(
        self,
        user_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 20,
    ) -> List[MemoryRecord]:
        """Return active memories ordered by importance (desc) and created_at (desc)."""
        matches = [
            r for r in self._records.values()
            if r.is_active and (user_id is None or r.user_id == user_id)
        ]
        if memory_type is not None:
            matches = [r for r in matches if r.memory_type == memory_type]

        matches.sort(key=lambda r: (r.importance, r.created_at), reverse=True)
        return matches[:limit]

    async def get_memory_by_id(self, memory_id: str) -> Optional[MemoryRecord]:
        """Fetch memory by ID."""
        return self._records.get(memory_id)

    async def touch_memory(
        self,
        memory_id: str,
        importance: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> Optional[MemoryRecord]:
        """Touch an existing memory to refresh timestamp and max importance/confidence."""
        record = self._records.get(memory_id)
        if record is None:
            return None

        record.updated_at = datetime.now(timezone.utc)
        if importance is not None:
            record.importance = max(record.importance, importance)
        if confidence is not None:
            record.confidence = max(record.confidence, confidence)
        return record

    async def deactivate_memory(self, memory_id: str) -> bool:
        """Deactivate a memory record."""
        record = self._records.get(memory_id)
        if record is None:
            return False
        record.is_active = False
        record.updated_at = datetime.now(timezone.utc)
        return True

    async def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        is_active: Optional[bool] = None,
        importance: Optional[int] = None,
        normalized_content: Optional[str] = None,
    ) -> Optional[MemoryRecord]:
        """Update existing memory."""
        record = self._records.get(memory_id)
        if record is None:
            return None

        if content is not None:
            record.content = content.strip()
            record.normalized_content = normalized_content or normalize_memory_text(record.content)
        if is_active is not None:
            record.is_active = is_active
        if importance is not None:
            record.importance = importance
        if normalized_content is not None and content is None:
            record.normalized_content = normalized_content

        record.updated_at = datetime.now(timezone.utc)
        return record

    async def delete_memory(self, memory_id: str) -> bool:
        """Delete memory by ID."""
        if memory_id in self._records:
            del self._records[memory_id]
            return True
        return False

    async def clear_memories(self, user_id: str) -> int:
        """Clear all memories for a user."""
        to_delete = [k for k, v in self._records.items() if v.user_id == user_id]
        for k in to_delete:
            del self._records[k]
        return len(to_delete)


class PostgresMemoryStore(MemoryStore):
    """Authoritative production implementation of MemoryStore connecting to PostgreSQL via asyncpg."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        """Initialize with an existing asyncpg connection pool."""
        self.pool = pool

    async def save_memory(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: int = 3,
        confidence: float = 1.0,
        source_conversation_id: Optional[str] = None,
        normalized_content: Optional[str] = None,
    ) -> MemoryRecord:
        """Save candidate memory to PostgreSQL with deduplication and replacement."""
        cleaned_content = content.strip()
        norm = normalized_content or normalize_memory_text(cleaned_content)
        now = datetime.now(timezone.utc)

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                # 1. Exact Duplicate Detection fallback
                existing = await conn.fetchrow(
                    """
                    SELECT id, importance, confidence FROM memories
                    WHERE user_id = $1 AND is_active = TRUE AND memory_type = $2 
                      AND (LOWER(content) = LOWER($3) OR normalized_content = $4)
                    """,
                    user_id,
                    memory_type.value,
                    cleaned_content,
                    norm,
                )
                if existing:
                    memory_id = existing["id"]
                    new_importance = max(existing["importance"], importance)
                    new_confidence = max(existing["confidence"], confidence)
                    await conn.execute(
                        """
                        UPDATE memories
                        SET importance = $1, confidence = $2, updated_at = $3
                        WHERE id = $4
                        """,
                        new_importance,
                        new_confidence,
                        now,
                        memory_id,
                    )
                    return await self.get_memory_by_id(memory_id)  # type: ignore

                # 2. Legacy Single-Value Profile Replacement fallback
                if memory_type == MemoryType.USER_PROFILE and "name is" in cleaned_content.lower():
                    await conn.execute(
                        """
                        UPDATE memories
                        SET is_active = FALSE, updated_at = $1
                        WHERE user_id = $2 AND memory_type = 'USER_PROFILE' AND is_active = TRUE AND LOWER(content) LIKE '%name is%'
                        """,
                        now,
                        user_id,
                    )

                # 3. Insert new memory record
                new_id = str(uuid.uuid4())
                await conn.execute(
                    """
                    INSERT INTO memories (
                        id, user_id, content, normalized_content, memory_type, importance, confidence,
                        source_conversation_id, is_active, created_at, updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    """,
                    new_id,
                    user_id,
                    cleaned_content,
                    norm,
                    memory_type.value,
                    importance,
                    confidence,
                    source_conversation_id,
                    True,
                    now,
                    now,
                )

                return MemoryRecord(
                    id=new_id,
                    user_id=user_id,
                    content=cleaned_content,
                    normalized_content=norm,
                    memory_type=memory_type,
                    importance=importance,
                    confidence=confidence,
                    source_conversation_id=source_conversation_id,
                    is_active=True,
                    created_at=now,
                    updated_at=now,
                )

    async def get_active_memories(
        self,
        user_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 20,
    ) -> List[MemoryRecord]:
        """Fetch active memories from PostgreSQL. If user_id is None, fetch across all users."""
        query = """
            SELECT id, user_id, content, normalized_content, memory_type, importance, confidence,
                   source_conversation_id, is_active, created_at, updated_at
            FROM memories
            WHERE is_active = TRUE
        """
        params: List[Any] = []

        if user_id is not None:
            params.append(user_id)
            query += f" AND user_id = ${len(params)}"

        if memory_type is not None:
            params.append(memory_type.value)
            query += f" AND memory_type = ${len(params)}"

        params.append(limit)
        query += f" ORDER BY importance DESC, created_at DESC LIMIT ${len(params)}"

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [
                MemoryRecord(
                    id=row["id"],
                    user_id=row["user_id"],
                    content=row["content"],
                    normalized_content=row["normalized_content"] if "normalized_content" in row else None,
                    memory_type=MemoryType(row["memory_type"]),
                    importance=row["importance"],
                    confidence=row["confidence"],
                    source_conversation_id=row["source_conversation_id"],
                    is_active=row["is_active"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]

    async def get_memory_by_id(self, memory_id: str) -> Optional[MemoryRecord]:
        """Retrieve memory by ID from PostgreSQL."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, user_id, content, normalized_content, memory_type, importance, confidence,
                       source_conversation_id, is_active, created_at, updated_at
                FROM memories
                WHERE id = $1
                """,
                memory_id,
            )
            if not row:
                return None
            return MemoryRecord(
                id=row["id"],
                user_id=row["user_id"],
                content=row["content"],
                normalized_content=row["normalized_content"] if "normalized_content" in row else None,
                memory_type=MemoryType(row["memory_type"]),
                importance=row["importance"],
                confidence=row["confidence"],
                source_conversation_id=row["source_conversation_id"],
                is_active=row["is_active"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    async def touch_memory(
        self,
        memory_id: str,
        importance: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> Optional[MemoryRecord]:
        """Touch memory to refresh timestamp and max importance."""
        existing = await self.get_memory_by_id(memory_id)
        if not existing:
            return None

        new_importance = max(existing.importance, importance) if importance is not None else existing.importance
        new_confidence = max(existing.confidence, confidence) if confidence is not None else existing.confidence
        now = datetime.now(timezone.utc)

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memories
                SET importance = $1, confidence = $2, updated_at = $3
                WHERE id = $4
                """,
                new_importance,
                new_confidence,
                now,
                memory_id,
            )
            return await self.get_memory_by_id(memory_id)

    async def deactivate_memory(self, memory_id: str) -> bool:
        """Deactivate memory in PostgreSQL."""
        now = datetime.now(timezone.utc)
        async with self.pool.acquire() as conn:
            res = await conn.execute(
                """
                UPDATE memories
                SET is_active = FALSE, updated_at = $1
                WHERE id = $2 AND is_active = TRUE
                """,
                now,
                memory_id,
            )
            return res == "UPDATE 1"

    async def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        is_active: Optional[bool] = None,
        importance: Optional[int] = None,
        normalized_content: Optional[str] = None,
    ) -> Optional[MemoryRecord]:
        """Update memory in PostgreSQL."""
        existing = await self.get_memory_by_id(memory_id)
        if not existing:
            return None

        new_content = content.strip() if content is not None else existing.content
        new_norm = normalized_content or (normalize_memory_text(new_content) if content is not None else existing.normalized_content)
        new_is_active = is_active if is_active is not None else existing.is_active
        new_importance = importance if importance is not None else existing.importance
        now = datetime.now(timezone.utc)

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memories
                SET content = $1, normalized_content = $2, is_active = $3, importance = $4, updated_at = $5
                WHERE id = $6
                """,
                new_content,
                new_norm,
                new_is_active,
                new_importance,
                now,
                memory_id,
            )
            return await self.get_memory_by_id(memory_id)

    async def delete_memory(self, memory_id: str) -> bool:
        """Delete memory from PostgreSQL."""
        async with self.pool.acquire() as conn:
            res = await conn.execute("DELETE FROM memories WHERE id = $1", memory_id)
            return res == "DELETE 1"

    async def clear_memories(self, user_id: str) -> int:
        """Clear all memories for a user."""
        async with self.pool.acquire() as conn:
            res = await conn.execute("DELETE FROM memories WHERE user_id = $1", user_id)
            try:
                return int(res.split(" ")[1])
            except (IndexError, ValueError):
                return 0
