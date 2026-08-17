"""Development and debug API endpoints for inspecting, managing, and re-indexing persistent memories."""

import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.config import Settings, get_settings
from app.memory.embedding import EmbeddingClient, OllamaEmbeddingClient
from app.memory.models import (
    MemoryRecord,
    MemoryResponse,
    MemoryType,
    ReindexResponse,
    RetrievalDiagnostics,
)
from app.memory.retriever import (
    DeterministicMemoryRetriever,
    HybridMemoryRetriever,
    InMemoryMemoryRetriever,
    MemoryRetriever,
    PostgresMemoryRetriever,
    VectorMemoryRetriever,
)
from app.memory.service import MemoryService
from app.memory.store import InMemoryMemoryStore, MemoryStore, PostgresMemoryStore
from app.memory.vector_index import InMemoryVectorIndex, QdrantMemoryIndex, VectorIndex

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/memories", tags=["Memories (Debug)"])


def get_memory_store(request: Request) -> MemoryStore:
    """Retrieve the MemoryStore instance from application state."""
    store = getattr(request.app.state, "memory_store", None)
    if store is None:
        store = InMemoryMemoryStore()
        request.app.state.memory_store = store
    return store


def get_embedding_client(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[EmbeddingClient]:
    """Retrieve the EmbeddingClient instance from application state."""
    client = getattr(request.app.state, "embedding_client", None)
    if client is None:
        client = OllamaEmbeddingClient(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            timeout=settings.embedding_timeout_seconds,
        )
        request.app.state.embedding_client = client
    return client


def get_vector_index(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[VectorIndex]:
    """Retrieve the VectorIndex instance from application state."""
    index = getattr(request.app.state, "vector_index", None)
    if index is None:
        index = QdrantMemoryIndex(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            timeout=settings.qdrant_timeout_seconds,
            api_key=settings.qdrant_api_key,
        )
        request.app.state.vector_index = index
    return index


def get_memory_retriever(
    request: Request,
    memory_store: MemoryStore = Depends(get_memory_store),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
    vector_index: Optional[VectorIndex] = Depends(get_vector_index),
    settings: Settings = Depends(get_settings),
) -> MemoryRetriever:
    """Retrieve the MemoryRetriever instance from application state or construct strategy."""
    retriever = getattr(request.app.state, "memory_retriever", None)
    if retriever is not None and not (isinstance(retriever, InMemoryMemoryRetriever) and retriever.store is not memory_store):
        return retriever

    mode = settings.memory_retrieval_mode
    is_postgres = isinstance(memory_store, PostgresMemoryStore)
    pool = memory_store.pool if is_postgres else None

    det = (
        PostgresMemoryRetriever(pool=pool, settings=settings)
        if pool is not None
        else InMemoryMemoryRetriever(store=memory_store, settings=settings)
    )

    vec = (
        VectorMemoryRetriever(
            vector_index=vector_index,
            embedding_client=embedding_client,
            store=memory_store,
            settings=settings,
        )
        if (vector_index and embedding_client)
        else None
    )

    if mode == "vector" and vec is not None:
        retriever = vec
    elif mode == "hybrid" and vec is not None:
        retriever = HybridMemoryRetriever(deterministic_retriever=det, vector_retriever=vec, settings=settings)
    else:
        retriever = det

    request.app.state.memory_retriever = retriever
    return retriever


@router.get(
    "",
    response_model=List[MemoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List active memories (Development/Debug)",
    description="Retrieve active persistent memories for a user partition from authoritative PostgreSQL store.",
)
async def list_memories(
    user_id: Optional[str] = Query(default=None, description="User partition identifier."),
    memory_type: Optional[MemoryType] = Query(default=None, description="Optional category filter."),
    limit: int = Query(default=50, ge=1, le=100, description="Max memories to return."),
    store: MemoryStore = Depends(get_memory_store),
    settings: Settings = Depends(get_settings),
) -> List[MemoryResponse]:
    """List active memories."""
    target_user_id = user_id or settings.default_user_id
    records = await store.get_active_memories(
        user_id=target_user_id,
        memory_type=memory_type,
        limit=limit,
    )
    return [
        MemoryResponse(
            id=r.id,
            user_id=r.user_id,
            content=r.content,
            normalized_content=r.normalized_content,
            memory_type=r.memory_type,
            importance=r.importance,
            confidence=r.confidence,
            source_conversation_id=r.source_conversation_id,
            is_active=r.is_active,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in records
    ]


@router.get(
    "/retrieve",
    response_model=RetrievalDiagnostics,
    status_code=status.HTTP_200_OK,
    summary="Retrieve relevant memories with diagnostics (Development/Debug)",
    description="Debug endpoint returning candidate scores, component breakdowns, vector metrics, and selected Top-K memories.",
)
async def retrieve_memories_debug(
    query: str = Query(..., description="Query text to score against."),
    user_id: Optional[str] = Query(default=None, description="User partition identifier."),
    limit: Optional[int] = Query(default=None, ge=1, le=20, description="Top-K limit."),
    min_score: Optional[float] = Query(default=None, ge=0.0, le=1.0, description="Min score threshold."),
    retriever: MemoryRetriever = Depends(get_memory_retriever),
    settings: Settings = Depends(get_settings),
) -> RetrievalDiagnostics:
    """Debug memory retrieval with diagnostics."""
    target_user_id = user_id or settings.default_user_id
    return await retriever.retrieve_with_diagnostics(
        user_id=target_user_id,
        query=query,
        limit=limit,
        min_score=min_score,
    )


@router.post(
    "/reindex",
    response_model=ReindexResponse,
    status_code=status.HTTP_200_OK,
    summary="Backfill or index memories in Qdrant (Development/Maintenance)",
    description="Utility endpoint to read active memories from PostgreSQL, generate embeddings, and upsert to Qdrant.",
)
async def reindex_memories_endpoint(
    user_id: Optional[str] = Query(default=None, description="Optional user filter."),
    batch_size: int = Query(default=10, ge=1, le=50, description="Batch processing size."),
    store: MemoryStore = Depends(get_memory_store),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
    vector_index: Optional[VectorIndex] = Depends(get_vector_index),
    settings: Settings = Depends(get_settings),
) -> ReindexResponse:
    """Re-index memories into Qdrant."""
    if embedding_client is None or vector_index is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Embedding client or Vector index is not configured.",
        )
    service = MemoryService(
        store=store,
        extractor=None,  # type: ignore
        embedding_client=embedding_client,
        vector_index=vector_index,
    )
    processed, succeeded, failed = await service.reindex_memories(
        user_id=user_id,
        batch_size=batch_size,
    )
    return ReindexResponse(
        total_processed=processed,
        total_succeeded=succeeded,
        total_failed=failed,
        collection_name=settings.qdrant_collection,
        model_name=embedding_client.model_name,
    )


@router.get(
    "/{memory_id}",
    response_model=MemoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get memory by ID (Development/Debug)",
)
async def get_memory(
    memory_id: str,
    store: MemoryStore = Depends(get_memory_store),
) -> MemoryResponse:
    """Fetch a single memory by ID."""
    record = await store.get_memory_by_id(memory_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory with ID '{memory_id}' not found.",
        )
    return MemoryResponse(
        id=record.id,
        user_id=record.user_id,
        content=record.content,
        normalized_content=record.normalized_content,
        memory_type=record.memory_type,
        importance=record.importance,
        confidence=record.confidence,
        source_conversation_id=record.source_conversation_id,
        is_active=record.is_active,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.delete(
    "/{memory_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete memory by ID (Development/Debug)",
)
async def delete_memory(
    memory_id: str,
    store: MemoryStore = Depends(get_memory_store),
    vector_index: Optional[VectorIndex] = Depends(get_vector_index),
) -> dict:
    """Delete a single memory by ID."""
    success = await store.delete_memory(memory_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory with ID '{memory_id}' not found.",
        )
    if vector_index is not None:
        await vector_index.delete_point(memory_id)
    return {"status": "deleted", "id": memory_id}


@router.delete(
    "",
    status_code=status.HTTP_200_OK,
    summary="Clear all memories for a user (Development/Debug)",
)
async def clear_all_memories(
    user_id: Optional[str] = Query(default=None, description="User partition identifier."),
    store: MemoryStore = Depends(get_memory_store),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Clear all memories for a user partition."""
    target_user_id = user_id or settings.default_user_id
    count = await store.clear_memories(user_id=target_user_id)
    return {"status": "cleared", "user_id": target_user_id, "deleted_count": count}
