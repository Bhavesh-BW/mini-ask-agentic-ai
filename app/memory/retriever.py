"""MemoryRetriever abstraction and concrete strategies: Deterministic, Qdrant Vector, and Hybrid."""

import logging
import math
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import asyncpg

from app.config import Settings, get_settings
from app.memory.embedding import EmbeddingClient, EmbeddingError
from app.memory.models import (
    MemoryRecord,
    MemoryScoreBreakdown,
    MemoryType,
    RetrievalDiagnostics,
    ScoredMemoryRecord,
)
from app.memory.normalizer import extract_memory_tokens, normalize_memory_text
from app.memory.store import MemoryStore
from app.memory.vector_index import VectorIndex, VectorIndexError

logger = logging.getLogger(__name__)

BROAD_IDENTITY_QUERY_PATTERNS = [
    r"\bwho\s+am\s+i\b",
    r"\bwho\s+i\s+am\b",
    r"\babout\s+me\b",
    r"\babout\s+myself\b",
    r"\bmy\s+background\b",
    r"\bmy\s+profile\b",
    r"\bdo\s+you\s+know\s+me\b",
    r"\bremember\s+me\b",
    r"\bremember\s+who\s+i\s+am\b",
    r"\btell\s+me\s+about\s+me\b",
    r"\bwhat\s+do\s+you\s+know\s+about\s+me\b",
    r"\bwho\s+are\s+you\s+talking\s+to\b",
]

STOP_WORDS = {
    "what", "is", "the", "a", "an", "for", "in", "to", "my", "i", "do",
    "you", "tell", "about", "me", "which", "should", "how", "can", "of",
}


def is_broad_identity_query(query: str) -> bool:
    """Check if the query is a broad self-introduction or identity inquiry about the user."""
    lowered = query.lower().strip()
    for pattern in BROAD_IDENTITY_QUERY_PATTERNS:
        if re.search(pattern, lowered):
            return True
    return False


def _stem_token(token: str) -> str:
    """Lightweight suffix stemmer for matching plurals and common inflections."""
    t = token.lower()
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 4:
        return t[:-3]
    if t.endswith("ed") and len(t) > 3:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 2:
        return t[:-1]
    return t


def calculate_recency_score(updated_at: datetime, decay_lambda: float = 0.05) -> float:
    """Compute exponential recency decay score in [0.0, 1.0]."""
    now = datetime.now(timezone.utc)
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(timezone.utc)
    delta_days = max(0.0, (now - updated_at).total_seconds() / 86400.0)
    return math.exp(-decay_lambda * delta_days)


def calculate_token_text_score(query: str, content: str) -> float:
    """Calculate token overlap text relevance score in [0.0, 1.0] with basic stemming."""
    query_tokens = extract_memory_tokens(query)
    informative_query_tokens = query_tokens - STOP_WORDS
    if not informative_query_tokens:
        informative_query_tokens = query_tokens

    if not informative_query_tokens:
        return 0.0

    content_tokens = extract_memory_tokens(content)
    if not content_tokens:
        return 0.0

    stemmed_query = {_stem_token(t) for t in informative_query_tokens}
    stemmed_content = {_stem_token(t) for t in content_tokens}

    matched = stemmed_query.intersection(stemmed_content)
    if not matched:
        return 0.0

    # Overlap relative to query terms
    overlap_ratio = len(matched) / len(stemmed_query)
    return min(1.0, max(0.0, overlap_ratio))


# ============================================================================
# MemoryRetriever Abstraction
# ============================================================================


class MemoryRetriever(ABC):
    """Abstract interface for memory retrieval strategies."""

    @abstractmethod
    async def retrieve(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        """Retrieve Top-K relevant active memories for a given query."""
        pass

    @abstractmethod
    async def retrieve_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalDiagnostics:
        """Retrieve Top-K memories along with full diagnostic scoring breakdown."""
        pass


# ============================================================================
# 1. Deterministic Lexical Retrievers (Phase 5)
# ============================================================================


class InMemoryMemoryRetriever(MemoryRetriever):
    """In-memory deterministic lexical retriever (token overlap + multi-factor scoring)."""

    def __init__(
        self,
        store: MemoryStore,
        settings: Optional[Settings] = None,
    ) -> None:
        self.store = store
        self.settings = settings or get_settings()

    async def retrieve_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalDiagnostics:
        top_k = limit or self.settings.retrieval_top_k
        threshold = min_score if min_score is not None else self.settings.retrieval_min_score

        active_memories = await self.store.get_active_memories(user_id=user_id, limit=200)
        scored_candidates: List[ScoredMemoryRecord] = []
        is_identity = is_broad_identity_query(query)

        for record in active_memories:
            text_score = calculate_token_text_score(query=query, content=record.content)
            norm_text_score = min(1.0, max(0.0, text_score))

            if record.memory_type == MemoryType.USER_PROFILE:
                profile_score = 1.0 if (is_identity or norm_text_score > 0.0) else 0.0
            else:
                profile_score = 0.0

            importance_score = min(1.0, max(0.2, record.importance / 5.0))
            recency_score = calculate_recency_score(
                updated_at=record.updated_at,
                decay_lambda=self.settings.retrieval_recency_decay_lambda,
            )

            # Relevance gating: Must have text match OR be broad identity profile
            if norm_text_score <= 0.0 and not (record.memory_type == MemoryType.USER_PROFILE and is_identity):
                final_score = 0.0
            else:
                final_score = (
                    self.settings.retrieval_weight_text * norm_text_score
                    + self.settings.retrieval_weight_profile * profile_score
                    + self.settings.retrieval_weight_importance * importance_score
                    + self.settings.retrieval_weight_recency * recency_score
                )
                final_score = min(1.0, max(0.0, final_score))

            breakdown = MemoryScoreBreakdown(
                text_score=round(norm_text_score, 4),
                vector_score=None,
                profile_score=round(profile_score, 4),
                importance_score=round(importance_score, 4),
                recency_score=round(recency_score, 4),
                final_score=round(final_score, 4),
                retrieval_mode="deterministic",
            )
            scored_candidates.append(
                ScoredMemoryRecord(
                    record=record,
                    final_score=round(final_score, 4),
                    breakdown=breakdown,
                )
            )

        scored_candidates.sort(
            key=lambda s: (s.final_score, s.record.importance, s.record.updated_at),
            reverse=True,
        )

        selected = [s.record for s in scored_candidates if s.final_score >= threshold][:top_k]

        return RetrievalDiagnostics(
            query=query,
            retrieval_mode="deterministic",
            total_candidates=len(active_memories),
            scored_candidates=scored_candidates,
            selected_records=selected,
        )

    async def retrieve(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        diagnostics = await self.retrieve_with_diagnostics(
            user_id=user_id,
            query=query,
            limit=limit,
            min_score=min_score,
        )
        return diagnostics.selected_records


class PostgresMemoryRetriever(MemoryRetriever):
    """PostgreSQL deterministic lexical retriever using websearch_to_tsquery and ts_rank_cd."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        settings: Optional[Settings] = None,
    ) -> None:
        self.pool = pool
        self.settings = settings or get_settings()

    async def retrieve_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalDiagnostics:
        top_k = limit or self.settings.retrieval_top_k
        threshold = min_score if min_score is not None else self.settings.retrieval_min_score
        clean_query = query.strip()
        is_identity = is_broad_identity_query(clean_query)

        sql = """
            SELECT id, user_id, content, normalized_content, memory_type, importance, confidence,
                   source_conversation_id, is_active, created_at, updated_at,
                   COALESCE(
                       ts_rank_cd(
                           to_tsvector('english', content),
                           websearch_to_tsquery('english', $2)
                       ),
                       0.0
                   ) AS raw_rank
            FROM memories
            WHERE user_id = $1 AND is_active = TRUE
        """

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, user_id, clean_query)

        scored_candidates: List[ScoredMemoryRecord] = []
        for row in rows:
            record = MemoryRecord(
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

            raw_rank = float(row["raw_rank"])
            fts_normalized_score = min(1.0, max(0.0, raw_rank * 2.0))
            token_fallback_score = calculate_token_text_score(clean_query, record.content)
            norm_text_score = max(fts_normalized_score, token_fallback_score)

            if record.memory_type == MemoryType.USER_PROFILE:
                profile_score = 1.0 if (is_identity or norm_text_score > 0.0) else 0.0
            else:
                profile_score = 0.0

            importance_score = min(1.0, max(0.2, record.importance / 5.0))
            recency_score = calculate_recency_score(
                updated_at=record.updated_at,
                decay_lambda=self.settings.retrieval_recency_decay_lambda,
            )

            if norm_text_score <= 0.0 and not (record.memory_type == MemoryType.USER_PROFILE and is_identity):
                final_score = 0.0
            else:
                final_score = (
                    self.settings.retrieval_weight_text * norm_text_score
                    + self.settings.retrieval_weight_profile * profile_score
                    + self.settings.retrieval_weight_importance * importance_score
                    + self.settings.retrieval_weight_recency * recency_score
                )
                final_score = min(1.0, max(0.0, final_score))

            breakdown = MemoryScoreBreakdown(
                text_score=round(norm_text_score, 4),
                vector_score=None,
                profile_score=round(profile_score, 4),
                importance_score=round(importance_score, 4),
                recency_score=round(recency_score, 4),
                final_score=round(final_score, 4),
                retrieval_mode="deterministic",
            )
            scored_candidates.append(
                ScoredMemoryRecord(
                    record=record,
                    final_score=round(final_score, 4),
                    breakdown=breakdown,
                )
            )

        scored_candidates.sort(
            key=lambda s: (s.final_score, s.record.importance, s.record.updated_at),
            reverse=True,
        )

        selected = [s.record for s in scored_candidates if s.final_score >= threshold][:top_k]

        return RetrievalDiagnostics(
            query=clean_query,
            retrieval_mode="deterministic",
            total_candidates=len(rows),
            scored_candidates=scored_candidates,
            selected_records=selected,
        )

    async def retrieve(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        diagnostics = await self.retrieve_with_diagnostics(
            user_id=user_id,
            query=query,
            limit=limit,
            min_score=min_score,
        )
        return diagnostics.selected_records


# Aliases for clean naming
DeterministicMemoryRetriever = InMemoryMemoryRetriever


# ============================================================================
# 2. Vector Memory Retriever (Phase 5.2 - Qdrant + PostgreSQL)
# ============================================================================


class VectorMemoryRetriever(MemoryRetriever):
    """Semantic vector retriever querying Qdrant for point IDs and fetching full records from PostgreSQL."""

    def __init__(
        self,
        vector_index: VectorIndex,
        embedding_client: EmbeddingClient,
        store: MemoryStore,
        settings: Optional[Settings] = None,
    ) -> None:
        self.vector_index = vector_index
        self.embedding_client = embedding_client
        self.store = store
        self.settings = settings or get_settings()

    async def retrieve_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalDiagnostics:
        top_k = limit or self.settings.retrieval_top_k
        min_sim = min_score if min_score is not None else self.settings.retrieval_vector_min_similarity

        # 1. Generate dense query vector
        query_vector = await self.embedding_client.embed_text(query)

        # 2. Search Qdrant for matching point IDs & cosine similarity
        hits = await self.vector_index.search(
            query_vector=query_vector,
            user_id=user_id,
            limit=50,
            min_similarity=min_sim,
        )

        scored_candidates: List[ScoredMemoryRecord] = []

        # 3. Retrieve authoritative full records from PostgreSQL / MemoryStore
        for memory_id, similarity in hits:
            record = await self.store.get_memory_by_id(memory_id)
            if not record or not record.is_active or record.user_id != user_id:
                continue

            sim_score = max(0.0, min(1.0, similarity))
            importance_score = min(1.0, max(0.2, record.importance / 5.0))
            recency_score = calculate_recency_score(
                updated_at=record.updated_at,
                decay_lambda=self.settings.retrieval_recency_decay_lambda,
            )

            final_score = sim_score

            breakdown = MemoryScoreBreakdown(
                text_score=0.0,
                vector_score=round(sim_score, 4),
                profile_score=0.0,
                importance_score=round(importance_score, 4),
                recency_score=round(recency_score, 4),
                final_score=round(final_score, 4),
                retrieval_mode="vector",
            )
            scored_candidates.append(
                ScoredMemoryRecord(
                    record=record,
                    final_score=round(final_score, 4),
                    breakdown=breakdown,
                )
            )

        scored_candidates.sort(
            key=lambda s: (s.final_score, s.record.importance, s.record.updated_at),
            reverse=True,
        )

        selected = [s.record for s in scored_candidates if s.final_score >= min_sim][:top_k]

        return RetrievalDiagnostics(
            query=query,
            retrieval_mode="vector",
            embedding_model=self.embedding_client.model_name,
            total_candidates=len(hits),
            scored_candidates=scored_candidates,
            selected_records=selected,
        )

    async def retrieve(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        diag = await self.retrieve_with_diagnostics(
            user_id=user_id,
            query=query,
            limit=limit,
            min_score=min_score,
        )
        return diag.selected_records


# ============================================================================
# 3. Hybrid Memory Retriever (Phase 5.2 - Qdrant Vector + Lexical FTS)
# ============================================================================


class HybridMemoryRetriever(MemoryRetriever):
    """Hybrid Memory Retriever combining PostgreSQL lexical FTS and Qdrant vector similarity with fallback."""

    def __init__(
        self,
        deterministic_retriever: MemoryRetriever,
        vector_retriever: Optional[MemoryRetriever] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.deterministic_retriever = deterministic_retriever
        self.vector_retriever = vector_retriever
        self.settings = settings or get_settings()

    async def retrieve_with_diagnostics(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalDiagnostics:
        top_k = limit or self.settings.retrieval_top_k
        threshold = min_score if min_score is not None else self.settings.retrieval_min_score
        is_identity = is_broad_identity_query(query)

        # 1. Deterministic Lexical Candidates (PostgreSQL)
        lex_diag = await self.deterministic_retriever.retrieve_with_diagnostics(
            user_id=user_id,
            query=query,
            limit=50,
            min_score=0.0,
        )
        lex_map: Dict[str, ScoredMemoryRecord] = {s.record.id: s for s in lex_diag.scored_candidates}

        # 2. Vector Candidates (Qdrant - with graceful fallback on error)
        vec_map: Dict[str, ScoredMemoryRecord] = {}
        embedding_model_used = None

        if self.vector_retriever is not None:
            try:
                vec_diag = await self.vector_retriever.retrieve_with_diagnostics(
                    user_id=user_id,
                    query=query,
                    limit=50,
                    min_score=0.0,
                )
                vec_map = {s.record.id: s for s in vec_diag.scored_candidates}
                embedding_model_used = vec_diag.embedding_model
            except Exception as exc:
                logger.warning(
                    "Hybrid retrieval falling back to deterministic lexical search due to vector index error: %s",
                    exc,
                )
                # Graceful fallback: return lexical results
                return lex_diag

        # 3. Combine Candidates
        all_ids = set(lex_map.keys()).union(vec_map.keys())
        scored_candidates: List[ScoredMemoryRecord] = []

        w_vec = self.settings.retrieval_hybrid_weight_vector
        w_lex = self.settings.retrieval_hybrid_weight_lexical
        w_prof = self.settings.retrieval_weight_profile
        w_imp = self.settings.retrieval_weight_importance
        w_rec = self.settings.retrieval_weight_recency

        for mid in all_ids:
            lex_cand = lex_map.get(mid)
            vec_cand = vec_map.get(mid)
            record = (lex_cand or vec_cand).record

            lex_score = lex_cand.breakdown.text_score if lex_cand else 0.0
            vec_score = vec_cand.breakdown.vector_score if (vec_cand and vec_cand.breakdown.vector_score is not None) else 0.0

            if record.memory_type == MemoryType.USER_PROFILE:
                profile_score = 1.0 if (is_identity or lex_score > 0.0 or vec_score >= self.settings.retrieval_vector_min_similarity) else 0.0
            else:
                profile_score = 0.0

            importance_score = min(1.0, max(0.2, record.importance / 5.0))
            recency_score = calculate_recency_score(
                updated_at=record.updated_at,
                decay_lambda=self.settings.retrieval_recency_decay_lambda,
            )

            # Relevance gating: must have lexical match OR semantic match OR broad identity profile
            is_semantically_relevant = vec_score >= self.settings.retrieval_vector_min_similarity
            is_lexically_relevant = lex_score > 0.0
            is_profile_identity = (record.memory_type == MemoryType.USER_PROFILE and is_identity)

            if not (is_semantically_relevant or is_lexically_relevant or is_profile_identity):
                final_score = 0.0
            else:
                final_score = (
                    w_vec * vec_score
                    + w_lex * lex_score
                    + w_prof * profile_score
                    + w_imp * importance_score
                    + w_rec * recency_score
                )
                final_score = min(1.0, max(0.0, final_score))

            breakdown = MemoryScoreBreakdown(
                text_score=round(lex_score, 4),
                vector_score=round(vec_score, 4) if vec_cand else None,
                profile_score=round(profile_score, 4),
                importance_score=round(importance_score, 4),
                recency_score=round(recency_score, 4),
                final_score=round(final_score, 4),
                retrieval_mode="hybrid",
            )
            scored_candidates.append(
                ScoredMemoryRecord(
                    record=record,
                    final_score=round(final_score, 4),
                    breakdown=breakdown,
                )
            )

        scored_candidates.sort(
            key=lambda s: (s.final_score, s.record.importance, s.record.updated_at),
            reverse=True,
        )

        selected = [s.record for s in scored_candidates if s.final_score >= threshold][:top_k]

        return RetrievalDiagnostics(
            query=query,
            retrieval_mode="hybrid",
            embedding_model=embedding_model_used,
            total_candidates=len(all_ids),
            scored_candidates=scored_candidates,
            selected_records=selected,
        )

    async def retrieve(
        self,
        user_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[MemoryRecord]:
        diag = await self.retrieve_with_diagnostics(
            user_id=user_id,
            query=query,
            limit=limit,
            min_score=min_score,
        )
        return diag.selected_records
