"""Domain models and schemas for persistent memory, reconciliation, vector index, and retrieval diagnostics."""

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class MemoryType(str, Enum):
    """Categorical types for persistent memories."""

    USER_PROFILE = "USER_PROFILE"
    PREFERENCE = "PREFERENCE"
    GOAL = "GOAL"
    PROJECT = "PROJECT"
    FACT = "FACT"


class ReconciliationAction(str, Enum):
    """Actions decided during semantic memory reconciliation."""

    NOOP = "NOOP"      # Candidate is semantically identical to existing memory; touch timestamp only
    UPDATE = "UPDATE"  # Candidate updates, contradicts, or refines an existing memory; deactivate old and replace
    ADD = "ADD"        # Candidate is a distinct, new fact; insert as new record


class ReconciliationDecision(BaseModel):
    """Structured decision returned by the MemoryReconciler."""

    action: ReconciliationAction = Field(..., description="Action to take: NOOP, UPDATE, or ADD.")
    target_id: Optional[str] = Field(default=None, description="ID of the existing memory to touch or update.")
    updated_content: Optional[str] = Field(default=None, description="Refined content if updating an existing memory.")
    reason: Optional[str] = Field(default=None, description="Brief justification for the reconciliation decision.")


class MemoryRecord(BaseModel):
    """Represents an authoritative long-term memory record stored in PostgreSQL."""

    id: str = Field(..., description="Unique UUID identifying the memory record.")
    user_id: str = Field(..., description="Educational partition identifier for user ownership.")
    content: str = Field(..., description="Factual content or statement of the memory.")
    normalized_content: Optional[str] = Field(default=None, description="Deterministic canonical form for fast matching.")
    memory_type: MemoryType = Field(..., description="Structured category of the memory.")
    importance: int = Field(default=3, ge=1, le=5, description="Significance rating from 1 (low) to 5 (critical).")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence score.")
    source_conversation_id: Optional[str] = Field(default=None, description="Conversation session where memory originated.")
    is_active: bool = Field(default=True, description="Whether the memory is active or superseded/deactivated.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Timestamp when created.")
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Timestamp when last updated.")


class MemoryCandidate(BaseModel):
    """An atomic candidate memory extracted from a dialogue exchange."""

    content: str = Field(..., description="Atomic factual memory statement with canonical subject.")
    memory_type: MemoryType = Field(..., description="Inferred category.")
    importance: int = Field(default=3, ge=1, le=5, description="Estimated importance rating.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score.")


class MemoryExtractionResult(BaseModel):
    """Container for candidate memories parsed from LLM JSON output."""

    memories: List[MemoryCandidate] = Field(default_factory=list)


class MemoryScoreBreakdown(BaseModel):
    """Detailed breakdown of deterministic and vector relevance scoring components."""

    text_score: float = Field(default=0.0, description="Normalized lexical/full-text matching score [0.0, 1.0].")
    vector_score: Optional[float] = Field(default=None, description="Cosine similarity score from Qdrant vector search [0.0, 1.0].")
    profile_score: float = Field(default=0.0, description="Query-aware profile pinning score [0.0, 1.0].")
    importance_score: float = Field(default=0.0, description="Normalized importance score [0.2, 1.0].")
    recency_score: float = Field(default=0.0, description="Exponential recency decay score [0.0, 1.0].")
    final_score: float = Field(..., description="Weighted composite score [0.0, 1.0].")
    retrieval_mode: str = Field(default="deterministic", description="Strategy used ('deterministic', 'vector', 'hybrid').")


class ScoredMemoryRecord(BaseModel):
    """An authoritative memory record paired with its retrieval relevance score and breakdown."""

    record: MemoryRecord
    final_score: float
    breakdown: MemoryScoreBreakdown


class RetrievalDiagnostics(BaseModel):
    """Diagnostics payload detailing memory retrieval ranking for observability."""

    query: str
    retrieval_mode: str = Field(default="deterministic", description="Active retrieval mode.")
    embedding_model: Optional[str] = Field(default=None, description="Embedding model used if vector/hybrid mode was active.")
    total_candidates: int
    scored_candidates: List[ScoredMemoryRecord]
    selected_records: List[MemoryRecord]


class ReindexResponse(BaseModel):
    """Response payload for memory re-indexing operations into Qdrant."""

    total_processed: int
    total_succeeded: int
    total_failed: int
    collection_name: str
    model_name: str


class MemoryResponse(BaseModel):
    """API response model for memory endpoints."""

    id: str
    user_id: str
    content: str
    normalized_content: Optional[str] = None
    memory_type: MemoryType
    importance: int
    confidence: float
    source_conversation_id: Optional[str] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime
