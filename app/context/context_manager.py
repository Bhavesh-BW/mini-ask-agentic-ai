"""Context manager responsible for budget management, incremental summarization, and LLM context assembly."""

import logging
from typing import Dict, List, Optional

from app.agent.models import ChatMessage
from app.context.summarizer import ConversationSummarizer
from app.context.summary_store import ConversationSummary, SummaryStore
from app.memory.models import MemoryRecord

logger = logging.getLogger(__name__)


class ContextManager:
    """Manages the assembly of conversation context for the Agent.

    Responsibilities:
    - Injects persistent long-term memories retrieved from MemoryStore.
    - Enforces a message-budget policy (MAX_RECENT_MESSAGES) on conversation history.
    - Preserves complete user/assistant dialogue pairs at the boundary.
    - Incrementally summarizes older expired turns using ConversationSummarizer.
    - Persists and retrieves summary state via SummaryStore.
    - Formats the unified context payload (Memories + Summary + Recent Turns + Current Turn) for LLMClient.
    """

    def __init__(
        self,
        summary_store: Optional[SummaryStore] = None,
        summarizer: Optional[ConversationSummarizer] = None,
        max_recent_messages: int = 4,
        enable_summarization: bool = True,
    ) -> None:
        """Initialize the ContextManager.

        Args:
            summary_store: Store managing persistent derived summaries per conversation.
            summarizer: Summarizer instance for condensing expired turns.
            max_recent_messages: Maximum count of recent raw messages to keep in high fidelity.
            enable_summarization: Toggle for automatic summarization of older turns.
        """
        self.summary_store = summary_store
        self.summarizer = summarizer
        self.max_recent_messages = max_recent_messages
        self.enable_summarization = enable_summarization

    @staticmethod
    def _calculate_pair_aligned_cutoff(history: List[ChatMessage], max_recent: int) -> int:
        """Calculate a history cutoff index that preserves complete user/assistant exchange pairs.

        Ensures that recent_messages never starts with an orphan 'assistant' response.
        """
        k = len(history)
        if k <= max_recent:
            return 0

        cutoff = k - max_recent
        # If the cutoff lands on an assistant response, advance to the next user turn
        # so recent_messages starts cleanly with a user turn
        while cutoff < k and history[cutoff].role != "user":
            cutoff += 1

        return cutoff

    async def build_context(
        self,
        conversation_id: str,
        message: str,
        history: Optional[List[ChatMessage]] = None,
        memories: Optional[List[MemoryRecord]] = None,
    ) -> List[Dict[str, str]]:
        """Construct the list of messages forming the complete context for the LLM.

        Args:
            conversation_id: Unique session identifier.
            message: The current user message.
            history: Optional list of previous ChatMessage instances from ConversationStore.
            memories: Optional list of persistent MemoryRecord instances from MemoryStore.

        Returns:
            A list of message dictionaries ready for LLM generation.
        """
        history = history or []
        k = len(history)

        # 1. Calculate the cutoff boundary for recent high-fidelity messages
        cutoff_index = self._calculate_pair_aligned_cutoff(history, self.max_recent_messages)

        logger.debug(
            "Building context for '%s': total_history=%d, cutoff_index=%d, max_recent=%d, memories=%d",
            conversation_id,
            k,
            cutoff_index,
            self.max_recent_messages,
            len(memories) if memories else 0,
        )

        # 2. Fetch existing summary state
        summary_text = ""
        last_summarized_index = 0

        if self.summary_store is not None:
            summary_obj = await self.summary_store.get_summary(conversation_id)
            if summary_obj is not None:
                summary_text = summary_obj.summary_text
                last_summarized_index = summary_obj.last_summarized_index

        # 3. Check if newly expired messages need incremental summarization
        if (
            self.enable_summarization
            and self.summarizer is not None
            and self.summary_store is not None
            and cutoff_index > last_summarized_index
        ):
            # Only summarize newly expired messages between last_summarized_index and cutoff_index
            new_messages_to_summarize = history[last_summarized_index:cutoff_index]

            try:
                logger.info(
                    "Incrementally summarizing %d messages for conversation '%s' (indices %d..%d)",
                    len(new_messages_to_summarize),
                    conversation_id,
                    last_summarized_index,
                    cutoff_index,
                )
                updated_summary_text = await self.summarizer.summarize(
                    existing_summary=summary_text if summary_text else None,
                    new_messages_to_summarize=new_messages_to_summarize,
                )

                # Persist updated summary state
                new_summary_obj = ConversationSummary(
                    summary_text=updated_summary_text,
                    last_summarized_index=cutoff_index,
                )
                await self.summary_store.set_summary(conversation_id, new_summary_obj)
                summary_text = updated_summary_text

            except Exception as exc:
                # Failure resilience: A summarization error must never fail the user request
                logger.warning(
                    "Incremental summarization failed for conversation '%s': %s. "
                    "Proceeding with existing summary and recent window.",
                    conversation_id,
                    exc,
                )

        # 4. Assemble final context payload for LLMClient
        context_messages: List[Dict[str, str]] = []

        # Grounding Block 1: Inject persistent long-term memories if present
        if memories:
            memory_lines = [f"- [{m.memory_type.value}] {m.content}" for m in memories]
            context_messages.append({
                "role": "system",
                "content": (
                    "Relevant persistent memories about the user:\n"
                    + "\n".join(memory_lines)
                ),
            })

        # Grounding Block 2: Inject session summary block if a summary exists
        if summary_text and summary_text.strip():
            context_messages.append({
                "role": "system",
                "content": f"Context summary of earlier conversation:\n{summary_text.strip()}",
            })

        # Recent high-fidelity messages within the budget
        recent_messages = history[cutoff_index:]
        for msg in recent_messages:
            context_messages.append({
                "role": msg.role,
                "content": msg.content,
            })

        # Current user turn
        context_messages.append({
            "role": "user",
            "content": message,
        })

        return context_messages
