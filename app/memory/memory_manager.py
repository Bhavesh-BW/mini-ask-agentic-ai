"""Memory manager architectural abstraction.

IMPORTANT ARCHITECTURAL NOTE:
This component is an architectural placeholder for Phase 1.
Persistent memory (PostgreSQL, vector stores, embeddings, retrieval) will be
implemented in Phase 4 (Persistent Memory) and Phase 5 (Memory Retrieval).
It contains NO fake implementations in Phase 1.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class MemoryManager(ABC):
    """Abstract interface for storing and retrieving long-term agent memories.
    
    In Phase 4 and Phase 5, concrete implementations will interface with persistent
    storage (e.g., PostgreSQL, vector databases) to persist conversation facts,
    user preferences, and episodic experiences.
    """

    @abstractmethod
    async def remember(self, conversation_id: str, key: str, value: Any) -> None:
        """Store a memory or fact associated with a conversation.

        Args:
            conversation_id: Session identifier.
            key: Semantic key or topic of the memory.
            value: The data or memory content to persist.

        Raises:
            NotImplementedError: Persistent memory is scheduled for Phase 4.
        """
        raise NotImplementedError("MemoryManager.remember will be implemented in Phase 4.")

    @abstractmethod
    async def recall(
        self,
        conversation_id: str,
        query: str,
        limit: int = 5,
    ) -> List[Any]:
        """Retrieve relevant memories matching a query.

        Args:
            conversation_id: Session identifier.
            query: Search query or semantic concept to recall.
            limit: Maximum number of memories to return.

        Raises:
            NotImplementedError: Memory retrieval is scheduled for Phase 5.
        """
        raise NotImplementedError("MemoryManager.recall will be implemented in Phase 5.")
