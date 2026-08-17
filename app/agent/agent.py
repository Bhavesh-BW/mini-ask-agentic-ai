"""Agent orchestration core."""

import logging
import time
from typing import Optional

from app.agent.llm import LLMClient
from app.agent.models import ChatMessage
from app.context.context_manager import ContextManager
from app.context.conversation_store import ConversationStore
from app.memory.extractor import MemoryExtractor
from app.memory.service import MemoryService
from app.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class Agent:
    """Core Agent coordinating memory retrieval, conversation context, and LLM generation.

    The Agent is an orchestrator:
    1. Dynamically retrieves relevant persistent memories via MemoryService.
    2. Retrieves conversation history from ConversationStore.
    3. Delegates context preparation to ContextManager.
    4. Delegates LLM communication to the LLMClient interface.
    5. Persists dialogue turns to ConversationStore upon success.
    6. Exposes a post-response hook for background memory processing via MemoryService.
    7. Logs lifecycle and execution latency.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        context_manager: ContextManager,
        conversation_store: ConversationStore,
        system_prompt: str,
        memory_service: Optional[MemoryService] = None,
        memory_store: Optional[MemoryStore] = None,
        memory_extractor: Optional[MemoryExtractor] = None,
        default_user_id: str = "default_user",
        retrieval_limit: int = 5,
        min_relevance_score: Optional[float] = None,
    ) -> None:
        """Initialize the Agent with dependencies.

        Args:
            llm_client: Concrete implementation of LLMClient abstraction.
            context_manager: Manager that builds conversation context.
            conversation_store: Storage mechanism for multi-turn conversation history.
            system_prompt: Configurable system prompt providing instructions to the LLM.
            memory_service: Orchestration service for memory extraction, reconciliation, and retrieval.
            memory_store: Direct memory store fallback if service is not provided.
            memory_extractor: Extractor identifying memory-worthy facts.
            default_user_id: Default educational user identifier.
            retrieval_limit: Maximum count of relevant memories to retrieve for prompt context.
            min_relevance_score: Threshold score below which memories are excluded.
        """
        self.llm_client = llm_client
        self.context_manager = context_manager
        self.conversation_store = conversation_store
        self.system_prompt = system_prompt
        self.memory_service = memory_service
        self.memory_store = memory_store
        self.memory_extractor = memory_extractor
        self.default_user_id = default_user_id
        self.retrieval_limit = retrieval_limit
        self.min_relevance_score = min_relevance_score

    async def handle_message(
        self,
        conversation_id: str,
        message: str,
        user_id: Optional[str] = None,
    ) -> str:
        """Handle an incoming user message and return the generated response.

        Args:
            conversation_id: Unique identifier for the conversation session.
            message: User's input message text.
            user_id: Optional educational user partition identifier.

        Returns:
            The LLM-generated response text.
        """
        uid = user_id or self.default_user_id
        logger.info(
            "Agent received message for conversation_id='%s', user_id='%s' (length=%d)",
            conversation_id,
            uid,
            len(message),
        )

        # 1. Dynamically retrieve relevant persistent memories (gracefully degraded on failure)
        memories = []
        try:
            if self.memory_service is not None:
                memories = await self.memory_service.retrieve_memories(
                    user_id=uid,
                    query=message,
                    limit=self.retrieval_limit,
                    min_score=self.min_relevance_score,
                )
                logger.debug(
                    "Retrieved %d relevant memories via MemoryService for query '%s' (user '%s')",
                    len(memories),
                    message,
                    uid,
                )
            elif self.memory_store is not None:
                memories = await self.memory_store.get_active_memories(user_id=uid)
                logger.debug("Retrieved %d active memories via MemoryStore for user '%s'", len(memories), uid)
        except Exception as exc:
            logger.warning("Failed to retrieve persistent memories for user '%s': %s", uid, exc)

        # 2. Retrieve existing conversation history
        history = await self.conversation_store.get_messages(conversation_id)

        # 3. Build complete context (Memories + Summary + Recent Turns + Current Turn)
        messages_context = await self.context_manager.build_context(
            conversation_id=conversation_id,
            message=message,
            history=history,
            memories=memories,
        )

        # 4. Invoke LLM with system prompt and combined context messages
        logger.info(
            "Starting LLM invocation for conversation_id='%s' (context_turns=%d)",
            conversation_id,
            len(messages_context),
        )
        start_time = time.perf_counter()

        try:
            response_text = await self.llm_client.generate(
                system_prompt=self.system_prompt,
                messages=messages_context,
            )
            elapsed_seconds = time.perf_counter() - start_time
            logger.info(
                "Completed LLM invocation for conversation_id='%s' in %.3fs (response_length=%d)",
                conversation_id,
                elapsed_seconds,
                len(response_text),
            )

            # 5. On successful response only, persist user message and assistant response
            await self.conversation_store.append_message(
                conversation_id,
                ChatMessage(role="user", content=message),
            )
            await self.conversation_store.append_message(
                conversation_id,
                ChatMessage(role="assistant", content=response_text),
            )

            return response_text

        except Exception as exc:
            elapsed_seconds = time.perf_counter() - start_time
            logger.error(
                "LLM invocation failed for conversation_id='%s' after %.3fs: %s",
                conversation_id,
                elapsed_seconds,
                exc,
            )
            raise

    async def extract_and_persist_memories(
        self,
        user_id: str,
        conversation_id: str,
        user_message: str,
        assistant_response: str,
    ) -> None:
        """Background hook to extract candidate memories, reconcile them, and persist to storage.

        Runs outside the critical HTTP response path via FastAPI BackgroundTasks.
        """
        try:
            if self.memory_service is not None:
                logger.debug(
                    "Processing background memory lifecycle via MemoryService for '%s'",
                    conversation_id,
                )
                await self.memory_service.process_turn(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    user_message=user_message,
                    assistant_response=assistant_response,
                )
            elif self.memory_extractor is not None and self.memory_store is not None:
                # Direct fallback for simple setups
                candidates = await self.memory_extractor.extract_memories(
                    user_message=user_message,
                    assistant_response=assistant_response,
                )
                for candidate in candidates:
                    await self.memory_store.save_memory(
                        user_id=user_id,
                        content=candidate.content,
                        memory_type=candidate.memory_type,
                        importance=candidate.importance,
                        confidence=candidate.confidence,
                        source_conversation_id=conversation_id,
                    )
        except Exception as exc:
            # Must never raise or crash the application
            logger.warning("Background memory processing failed: %s", exc)
