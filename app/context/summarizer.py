"""Conversation summarizer abstraction and LLM implementation."""

import logging
from abc import ABC, abstractmethod
from typing import List, Optional

from app.agent.llm import LLMClient
from app.agent.models import ChatMessage

logger = logging.getLogger(__name__)

DEFAULT_SUMMARIZER_SYSTEM_PROMPT = (
    "You are an expert conversation summarizer. "
    "Your job is to condense conversation history into a concise, factual summary. "
    "Preserve key facts, entity names, user preferences, and important context. "
    "Do not include conversational filler or pleasantries. "
    "Respond ONLY with the updated summary text."
)


class ConversationSummarizer(ABC):
    """Abstract interface for summarizing conversation history."""

    @abstractmethod
    async def summarize(
        self,
        existing_summary: Optional[str],
        new_messages_to_summarize: List[ChatMessage],
    ) -> str:
        """Create or update a concise summary incorporating new historical messages.

        Args:
            existing_summary: The existing running summary of earlier dialogue, if any.
            new_messages_to_summarize: List of ChatMessage instances to incorporate into the summary.

        Returns:
            An updated, concise summary string.
        """
        pass


class LLMConversationSummarizer(ConversationSummarizer):
    """Concrete summarizer querying an LLMClient to produce a running summary."""

    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str = DEFAULT_SUMMARIZER_SYSTEM_PROMPT,
    ) -> None:
        """Initialize the summarizer.

        Args:
            llm_client: The LLMClient instance used to generate the summary.
            system_prompt: The system prompt guiding the summarizer's output.
        """
        self.llm_client = llm_client
        self.system_prompt = system_prompt

    async def summarize(
        self,
        existing_summary: Optional[str],
        new_messages_to_summarize: List[ChatMessage],
    ) -> str:
        """Incorporate new messages into the existing summary via LLM completion."""
        if not new_messages_to_summarize:
            return existing_summary or ""

        # Format new messages into readable dialogue lines
        formatted_turns = []
        for msg in new_messages_to_summarize:
            role_label = "User" if msg.role == "user" else "Assistant"
            formatted_turns.append(f"{role_label}: {msg.content}")
        turns_text = "\n".join(formatted_turns)

        # Assemble prompt depending on whether an earlier summary exists
        if existing_summary and existing_summary.strip():
            user_prompt = (
                f"Existing summary of earlier conversation:\n{existing_summary.strip()}\n\n"
                f"New conversation turns to incorporate:\n{turns_text}\n\n"
                "Please update the summary to include the new information while keeping it concise and unified."
            )
        else:
            user_prompt = (
                f"Conversation turns to summarize:\n{turns_text}\n\n"
                "Please provide a concise factual summary of these conversation turns."
            )

        logger.debug(
            "Generating summary for %d new messages (has_existing_summary=%s)",
            len(new_messages_to_summarize),
            bool(existing_summary),
        )

        summary_result = await self.llm_client.generate(
            system_prompt=self.system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        return summary_result.strip()
