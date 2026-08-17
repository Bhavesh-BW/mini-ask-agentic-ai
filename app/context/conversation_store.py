"""Conversation storage abstraction and in-memory implementation."""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List

from app.agent.models import ChatMessage

logger = logging.getLogger(__name__)


class ConversationStore(ABC):
    """Abstract interface for storing and retrieving conversation message histories."""

    @abstractmethod
    async def get_messages(self, conversation_id: str) -> List[ChatMessage]:
        """Retrieve all messages for a specific conversation in chronological order.

        Args:
            conversation_id: Unique session identifier.

        Returns:
            List of ChatMessage instances belonging to the conversation.
        """
        pass

    @abstractmethod
    async def append_message(self, conversation_id: str, message: ChatMessage) -> None:
        """Append a message to a conversation's history.

        Args:
            conversation_id: Unique session identifier.
            message: The ChatMessage to append.
        """
        pass

    @abstractmethod
    async def clear_conversation(self, conversation_id: str) -> None:
        """Clear all messages associated with a conversation.

        Args:
            conversation_id: Unique session identifier.
        """
        pass


class InMemoryConversationStore(ConversationStore):
    """In-memory implementation of ConversationStore using a Python dictionary."""

    def __init__(self) -> None:
        """Initialize an empty in-memory conversation storage."""
        self._storage: Dict[str, List[ChatMessage]] = {}

    async def get_messages(self, conversation_id: str) -> List[ChatMessage]:
        """Return a copy of the message list for the given conversation ID."""
        messages = self._storage.get(conversation_id, [])
        return list(messages)

    async def append_message(self, conversation_id: str, message: ChatMessage) -> None:
        """Append a new message to the conversation history."""
        if conversation_id not in self._storage:
            self._storage[conversation_id] = []
        self._storage[conversation_id].append(message)
        logger.debug(
            "Appended %s message to conversation '%s' (total_turns=%d)",
            message.role,
            conversation_id,
            len(self._storage[conversation_id]),
        )

    async def clear_conversation(self, conversation_id: str) -> None:
        """Clear all messages for the specified conversation ID."""
        if conversation_id in self._storage:
            del self._storage[conversation_id]
            logger.debug("Cleared conversation history for '%s'", conversation_id)
