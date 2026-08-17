"""Summary storage abstraction and in-memory implementation."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class ConversationSummary:
    """Represents the derived summary state of a conversation."""

    summary_text: str
    last_summarized_index: int  # 0-indexed count of raw messages incorporated into this summary


class SummaryStore(ABC):
    """Abstract interface for storing and retrieving conversation summary states.
    
    This store is kept strictly separate from ConversationStore to ensure that raw
    chronological history is never mixed with derived or compressed summaries.
    """

    @abstractmethod
    async def get_summary(self, conversation_id: str) -> Optional[ConversationSummary]:
        """Retrieve the current summary state for a conversation.

        Args:
            conversation_id: Unique session identifier.

        Returns:
            The ConversationSummary if one exists, otherwise None.
        """
        pass

    @abstractmethod
    async def set_summary(
        self,
        conversation_id: str,
        summary: ConversationSummary,
    ) -> None:
        """Persist or update the summary state for a conversation.

        Args:
            conversation_id: Unique session identifier.
            summary: The ConversationSummary instance to store.
        """
        pass

    @abstractmethod
    async def clear_summary(self, conversation_id: str) -> None:
        """Clear any existing summary state for a conversation.

        Args:
            conversation_id: Unique session identifier.
        """
        pass


class InMemorySummaryStore(SummaryStore):
    """In-memory implementation of SummaryStore using a Python dictionary."""

    def __init__(self) -> None:
        """Initialize an empty in-memory summary storage."""
        self._storage: Dict[str, ConversationSummary] = {}

    async def get_summary(self, conversation_id: str) -> Optional[ConversationSummary]:
        """Return the ConversationSummary for the given conversation ID, or None."""
        return self._storage.get(conversation_id)

    async def set_summary(
        self,
        conversation_id: str,
        summary: ConversationSummary,
    ) -> None:
        """Store the summary state for the given conversation ID."""
        self._storage[conversation_id] = summary
        logger.debug(
            "Updated summary for conversation '%s' (last_summarized_index=%d, summary_length=%d)",
            conversation_id,
            summary.last_summarized_index,
            len(summary.summary_text),
        )

    async def clear_summary(self, conversation_id: str) -> None:
        """Remove the summary for the specified conversation ID."""
        if conversation_id in self._storage:
            del self._storage[conversation_id]
            logger.debug("Cleared summary state for '%s'", conversation_id)
