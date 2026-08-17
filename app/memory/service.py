"""MemoryService orchestration layer for extraction, normalization, reconciliation, vector indexing, and retrieval."""

import logging
import re
from typing import List, Optional, Tuple

from app.memory.embedding import EmbeddingClient
from app.memory.extractor import MemoryExtractor
from app.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    MemoryType,
    ReconciliationAction,
    RetrievalDiagnostics,
)
from app.memory.normalizer import is_exact_normalized_match, normalize_memory_text
from app.memory.reconciler import MemoryReconciler
from app.memory.retriever import MemoryRetriever
from app.memory.store import MemoryStore
from app.memory.vector_index import VectorIndex

logger = logging.getLogger(__name__)

META_COMMENTARY_INDICATORS = [
    "previously",
    "told you",
    "was incorrect",
    "earlier stated",
    "prior to",
    "corrected",
    "mistakenly",
    "changed their name from",
]


def _clean_reconciled_content(updated_content: Optional[str], candidate_content: str) -> str:
    """Ensure that the content persisted on an UPDATE is a clean factual statement without meta-commentary."""
    if not updated_content:
        return candidate_content.strip()

    lowered = updated_content.lower()
    for indicator in META_COMMENTARY_INDICATORS:
        if indicator in lowered:
            logger.debug(
                "Detected meta-commentary in updated_content ('%s'). Falling back to candidate content: '%s'",
                updated_content,
                candidate_content,
            )
            return candidate_content.strip()

    return updated_content.strip()


def _extract_name_value(text: str) -> Optional[str]:
    """Extract canonical name value from a USER_PROFILE statement if present."""
    match = re.search(r"\bname\s+is\s+([A-Za-z0-9_\-\s]+)", text, re.IGNORECASE)
    if match:
        raw_name = match.group(1).strip()
        cleaned = re.sub(r"[^\w\s]", "", raw_name).strip().lower()
        return cleaned if cleaned else None
    return None


class MemoryService:
    """Orchestrates persistent memory extraction, normalization, reconciliation, vector indexing, and retrieval.

    PostgreSQL serves as the authoritative source of truth for memory records.
    Qdrant serves as the semantic vector retrieval index.
    """

    def __init__(
        self,
        store: MemoryStore,
        extractor: Optional[MemoryExtractor] = None,
        reconciler: Optional[MemoryReconciler] = None,
        retriever: Optional[MemoryRetriever] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        vector_index: Optional[VectorIndex] = None,
    ) -> None:
        """Initialize the MemoryService with storage, reconciliation, and vector index dependencies."""
        self.store = store
        self.extractor = extractor
        self.reconciler = reconciler
        self.retriever = retriever
        self.embedding_client = embedding_client
        self.vector_index = vector_index

    async def get_active_memories(
        self,
        user_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 20,
    ) -> List[MemoryRecord]:
        """Retrieve active memories from the authoritative PostgreSQL store (across all users if user_id is None)."""
        return await self.store.get_active_memories(
            user_id=user_id,
            memory_type=memory_type,
            limit=limit,
        )

    async def retrieve_memories(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        """Retrieve the Top-K most relevant active memories for a given query."""
        if self.retriever is not None:
            return await self.retriever.retrieve(
                user_id=user_id,
                query=query,
                limit=limit,
                min_score=min_score,
            )
        # Fallback to active memories if retriever is not configured
        return await self.store.get_active_memories(user_id=user_id, limit=limit or 20)

    async def retrieve_memories_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> Optional[RetrievalDiagnostics]:
        """Retrieve Top-K memories along with diagnostic scoring breakdown for debugging."""
        if self.retriever is not None:
            return await self.retriever.retrieve_with_diagnostics(
                user_id=user_id,
                query=query,
                limit=limit,
                min_score=min_score,
            )
        return None

    async def _attach_vector_index(self, record: Optional[MemoryRecord]) -> None:
        """Asynchronously embed and upsert a memory record into Qdrant; non-blocking on error."""
        if record is None or self.embedding_client is None or self.vector_index is None:
            return
        try:
            vector = await self.embedding_client.embed_text(record.content)
            await self.vector_index.upsert_point(
                memory_id=record.id,
                vector=vector,
                user_id=record.user_id,
                memory_type=record.memory_type.value,
                is_active=record.is_active,
            )
            logger.debug("Successfully indexed memory '%s' in Qdrant.", record.id)
        except Exception as exc:
            logger.warning(
                "Non-blocking Qdrant vector indexing failed for memory '%s': %s",
                record.id,
                exc,
            )

    async def _deactivate_vector_point(self, memory_id: str) -> None:
        """Mark a memory point as inactive in Qdrant; non-blocking on error."""
        if self.vector_index is None:
            return
        try:
            await self.vector_index.deactivate_point(memory_id)
        except Exception as exc:
            logger.warning("Failed to deactivate point '%s' in Qdrant: %s", memory_id, exc)

    async def process_turn(
        self,
        user_id: str,
        conversation_id: str,
        user_message: str,
        assistant_response: str,
    ) -> List[MemoryRecord]:
        """Extract, normalize, reconcile, persist, and vector-index memories from a conversation turn."""
        if self.extractor is None:
            logger.debug("No MemoryExtractor configured; skipping memory extraction.")
            return []

        logger.debug("Processing dialogue turn for user '%s' in '%s'", user_id, conversation_id)

        # 1. Atomic candidate extraction
        candidates = await self.extractor.extract_memories(
            user_message=user_message,
            assistant_response=assistant_response,
        )

        if not candidates:
            logger.debug("No memory candidates extracted from turn.")
            return []

        processed_records: List[MemoryRecord] = []

        for candidate in candidates:
            norm_content = normalize_memory_text(candidate.content)

            # Retrieve existing active memories from PostgreSQL for this category
            existing_in_category = await self.store.get_active_memories(
                user_id=user_id,
                memory_type=candidate.memory_type,
                limit=50,
            )

            # Fast Path 1: If category is empty, insert immediately (0 LLM calls)
            if not existing_in_category:
                logger.info(
                    "Fast-path ADD: No existing memories for [%s]. Saving: %s",
                    candidate.memory_type.value,
                    candidate.content,
                )
                saved = await self.store.save_memory(
                    user_id=user_id,
                    content=candidate.content,
                    memory_type=candidate.memory_type,
                    importance=candidate.importance,
                    confidence=candidate.confidence,
                    source_conversation_id=conversation_id,
                    normalized_content=norm_content,
                )
                await self._attach_vector_index(saved)
                processed_records.append(saved)
                continue

            # Fast Path 2: Exact deterministic string/token match (0 LLM calls)
            exact_match = next(
                (
                    m for m in existing_in_category
                    if is_exact_normalized_match(m.content, candidate.content)
                ),
                None,
            )

            if exact_match is not None:
                logger.info(
                    "Fast-path NOOP: Exact match found for [%s] (ID: %s). Touching timestamp.",
                    candidate.memory_type.value,
                    exact_match.id,
                )
                touched = await self.store.touch_memory(
                    memory_id=exact_match.id,
                    importance=candidate.importance,
                    confidence=candidate.confidence,
                )
                if touched is not None:
                    processed_records.append(touched)
                continue

            # Fast Path 3: Mutually Exclusive Profile Attributes (e.g. User Name)
            cand_name = _extract_name_value(candidate.content)
            if candidate.memory_type == MemoryType.USER_PROFILE and cand_name:
                existing_name_record = next(
                    (m for m in existing_in_category if _extract_name_value(m.content) is not None),
                    None,
                )
                if existing_name_record is not None:
                    exist_name = _extract_name_value(existing_name_record.content)
                    if cand_name == exist_name:
                        # Same name paraphrase -> NOOP (touch existing memory, 0 duplicate records)
                        logger.info(
                            "Fast-path same-name NOOP: '%s' matches '%s' (ID: %s)",
                            candidate.content,
                            existing_name_record.content,
                            existing_name_record.id,
                        )
                        touched = await self.store.touch_memory(
                            memory_id=existing_name_record.id,
                            importance=candidate.importance,
                            confidence=candidate.confidence,
                        )
                        if touched is not None:
                            processed_records.append(touched)
                        continue
                    else:
                        # Different name -> Must UPDATE (deactivate old name record(s) and save new)
                        logger.info(
                            "Fast-path name UPDATE: '%s' -> '%s'",
                            existing_name_record.content,
                            candidate.content,
                        )
                        await self.store.deactivate_memory(existing_name_record.id)
                        await self._deactivate_vector_point(existing_name_record.id)

                        for m in existing_in_category:
                            if m.id != existing_name_record.id and _extract_name_value(m.content) is not None:
                                await self.store.deactivate_memory(m.id)
                                await self._deactivate_vector_point(m.id)

                        saved = await self.store.save_memory(
                            user_id=user_id,
                            content=candidate.content,
                            memory_type=candidate.memory_type,
                            importance=candidate.importance,
                            confidence=candidate.confidence,
                            source_conversation_id=conversation_id,
                            normalized_content=norm_content,
                        )
                        await self._attach_vector_index(saved)
                        processed_records.append(saved)
                        continue

            # Tier 2: Semantic Reconciliation via MemoryReconciler
            if self.reconciler is not None:
                decision = await self.reconciler.reconcile(
                    candidate=candidate,
                    existing_memories=existing_in_category,
                )

                if decision.action == ReconciliationAction.NOOP:
                    target_id = decision.target_id or existing_in_category[0].id
                    logger.info(
                        "Semantic NOOP: Candidate '%s' matches ID '%s' (%s). Touching timestamp.",
                        candidate.content,
                        target_id,
                        decision.reason,
                    )
                    touched = await self.store.touch_memory(
                        memory_id=target_id,
                        importance=candidate.importance,
                        confidence=candidate.confidence,
                    )
                    if touched is not None:
                        processed_records.append(touched)

                elif decision.action == ReconciliationAction.UPDATE:
                    if decision.target_id:
                        logger.info(
                            "Semantic UPDATE: Deactivating old memory '%s' (%s).",
                            decision.target_id,
                            decision.reason,
                        )
                        await self.store.deactivate_memory(decision.target_id)
                        await self._deactivate_vector_point(decision.target_id)

                    # Ensure clean factual content is saved (no meta-commentary)
                    new_content = _clean_reconciled_content(
                        updated_content=decision.updated_content,
                        candidate_content=candidate.content,
                    )

                    # If updating USER_PROFILE name, ensure no other active name records remain
                    if candidate.memory_type == MemoryType.USER_PROFILE and _extract_name_value(new_content) is not None:
                        for m in existing_in_category:
                            if m.id != decision.target_id and _extract_name_value(m.content) is not None:
                                await self.store.deactivate_memory(m.id)
                                await self._deactivate_vector_point(m.id)

                    saved = await self.store.save_memory(
                        user_id=user_id,
                        content=new_content,
                        memory_type=candidate.memory_type,
                        importance=candidate.importance,
                        confidence=candidate.confidence,
                        source_conversation_id=conversation_id,
                        normalized_content=normalize_memory_text(new_content),
                    )
                    await self._attach_vector_index(saved)
                    logger.info("Persisted updated memory: %s", new_content)
                    processed_records.append(saved)

                else:  # ReconciliationAction.ADD
                    logger.info(
                        "Semantic ADD: Adding distinct memory [%s]: %s (%s)",
                        candidate.memory_type.value,
                        candidate.content,
                        decision.reason,
                    )
                    saved = await self.store.save_memory(
                        user_id=user_id,
                        content=candidate.content,
                        memory_type=candidate.memory_type,
                        importance=candidate.importance,
                        confidence=candidate.confidence,
                        source_conversation_id=conversation_id,
                        normalized_content=norm_content,
                    )
                    await self._attach_vector_index(saved)
                    processed_records.append(saved)

            else:
                # No reconciler configured: default to direct save
                saved = await self.store.save_memory(
                    user_id=user_id,
                    content=candidate.content,
                    memory_type=candidate.memory_type,
                    importance=candidate.importance,
                    confidence=candidate.confidence,
                    source_conversation_id=conversation_id,
                    normalized_content=norm_content,
                )
                await self._attach_vector_index(saved)
                processed_records.append(saved)

        return processed_records

    async def reindex_memories(
        self,
        user_id: Optional[str] = None,
        batch_size: int = 10,
    ) -> Tuple[int, int, int]:
        """Read active memories from PostgreSQL, generate embeddings, and upsert points to Qdrant.

        If user_id is None, re-indexes active memories across ALL users.

        Returns:
            Tuple of (total_processed, total_succeeded, total_failed).
        """
        if self.embedding_client is None or self.vector_index is None:
            logger.warning("Cannot reindex: EmbeddingClient or VectorIndex is not configured.")
            return (0, 0, 0)

        # 1. Validate connection & ensure collection exists
        try:
            dim = await self.embedding_client.validate_connection()
            await self.vector_index.ensure_collection(dimension=dim)
        except Exception as exc:
            logger.error("Failed to initialize Qdrant collection during reindex: %s", exc)
            return (0, 0, 0)

        # 2. Fetch active memories from PostgreSQL across all users (or filtered by user_id)
        active_memories = await self.store.get_active_memories(
            user_id=user_id,
            limit=5000,
        )

        total_processed = len(active_memories)
        total_succeeded = 0
        total_failed = 0

        logger.info(
            "Starting re-indexing for %d active memories (user_id=%s) into Qdrant...",
            total_processed,
            user_id or "ALL",
        )

        for i in range(0, total_processed, batch_size):
            batch = active_memories[i:i + batch_size]
            for record in batch:
                try:
                    vec = await self.embedding_client.embed_text(record.content)
                    success = await self.vector_index.upsert_point(
                        memory_id=record.id,
                        vector=vec,
                        user_id=record.user_id,
                        memory_type=record.memory_type.value,
                        is_active=record.is_active,
                    )
                    if success:
                        total_succeeded += 1
                    else:
                        total_failed += 1
                except Exception as exc:
                    logger.warning("Failed to index memory '%s' in Qdrant: %s", record.id, exc)
                    total_failed += 1

        logger.info(
            "Completed re-indexing: processed=%d, succeeded=%d, failed=%d",
            total_processed,
            total_succeeded,
            total_failed,
        )
        return (total_processed, total_succeeded, total_failed)
