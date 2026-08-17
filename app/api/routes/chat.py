"""Chat route handling conversation requests with background memory extraction, reconciliation, and vector retrieval."""

import logging
from typing import Optional
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
import httpx

from app.agent.agent import Agent
from app.agent.llm import (
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    OllamaLLMClient,
)
from app.agent.models import ChatRequest, ChatResponse
from app.config import Settings, get_settings
from app.context.context_manager import ContextManager
from app.context.conversation_store import ConversationStore, InMemoryConversationStore
from app.context.summarizer import ConversationSummarizer, LLMConversationSummarizer
from app.context.summary_store import InMemorySummaryStore, SummaryStore
from app.memory.embedding import EmbeddingClient, OllamaEmbeddingClient
from app.memory.extractor import LLMMemoryExtractor, MemoryExtractor
from app.memory.reconciler import LLMMemoryReconciler, MemoryReconciler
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

router = APIRouter(prefix="/api/v1", tags=["Chat"])


# ============================================================================
# Dependency Providers
# ============================================================================


def get_shared_http_client(request: Request) -> Optional[httpx.AsyncClient]:
    """Retrieve shared httpx.AsyncClient from FastAPI application state if present."""
    return getattr(request.app.state, "http_client", None)


def get_conversation_store(request: Request) -> ConversationStore:
    """Retrieve the shared InMemoryConversationStore instance from application state."""
    store = getattr(request.app.state, "conversation_store", None)
    if store is None:
        store = InMemoryConversationStore()
        request.app.state.conversation_store = store
    return store


def get_summary_store(request: Request) -> SummaryStore:
    """Retrieve the shared InMemorySummaryStore instance from application state."""
    store = getattr(request.app.state, "summary_store", None)
    if store is None:
        store = InMemorySummaryStore()
        request.app.state.summary_store = store
    return store


def get_memory_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[MemoryStore]:
    """Retrieve the authoritative MemoryStore instance from application state if enabled."""
    if not settings.enable_persistent_memory:
        return None
    store = getattr(request.app.state, "memory_store", None)
    if store is None:
        store = InMemoryMemoryStore()
        request.app.state.memory_store = store
    return store


def get_embedding_client(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[EmbeddingClient]:
    """Retrieve the EmbeddingClient instance from application state or create fallback."""
    if not settings.enable_persistent_memory:
        return None
    client = getattr(request.app.state, "embedding_client", None)
    if client is None:
        http_client = get_shared_http_client(request)
        client = OllamaEmbeddingClient(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            timeout=settings.embedding_timeout_seconds,
            http_client=http_client,
        )
        request.app.state.embedding_client = client
    return client


def get_vector_index(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[VectorIndex]:
    """Retrieve the VectorIndex instance from application state or create fallback."""
    if not settings.enable_persistent_memory:
        return None
    index = getattr(request.app.state, "vector_index", None)
    if index is None:
        http_client = get_shared_http_client(request)
        index = QdrantMemoryIndex(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            timeout=settings.qdrant_timeout_seconds,
            api_key=settings.qdrant_api_key,
            http_client=http_client,
        )
        request.app.state.vector_index = index
    return index


def get_memory_retriever(
    request: Request,
    memory_store: Optional[MemoryStore] = Depends(get_memory_store),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
    vector_index: Optional[VectorIndex] = Depends(get_vector_index),
    settings: Settings = Depends(get_settings),
) -> Optional[MemoryRetriever]:
    """Retrieve the MemoryRetriever instance from application state or construct strategy."""
    if not settings.enable_persistent_memory or memory_store is None:
        return None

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


def get_llm_client(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> LLMClient:
    """Provide concrete LLM client configured from environment settings."""
    http_client = get_shared_http_client(request)
    return OllamaLLMClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
        http_client=http_client,
    )


def get_summarizer(
    llm_client: LLMClient = Depends(get_llm_client),
) -> ConversationSummarizer:
    """Provide the ConversationSummarizer dependency."""
    return LLMConversationSummarizer(llm_client=llm_client)


def get_memory_extractor(
    llm_client: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> Optional[MemoryExtractor]:
    """Provide MemoryExtractor dependency if persistent memory is enabled."""
    if not settings.enable_persistent_memory:
        return None
    return LLMMemoryExtractor(llm_client=llm_client)


def get_memory_reconciler(
    llm_client: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> Optional[MemoryReconciler]:
    """Provide MemoryReconciler dependency if persistent memory is enabled."""
    if not settings.enable_persistent_memory:
        return None
    return LLMMemoryReconciler(llm_client=llm_client)


def get_memory_service(
    memory_store: Optional[MemoryStore] = Depends(get_memory_store),
    memory_extractor: Optional[MemoryExtractor] = Depends(get_memory_extractor),
    memory_reconciler: Optional[MemoryReconciler] = Depends(get_memory_reconciler),
    memory_retriever: Optional[MemoryRetriever] = Depends(get_memory_retriever),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
    vector_index: Optional[VectorIndex] = Depends(get_vector_index),
    settings: Settings = Depends(get_settings),
) -> Optional[MemoryService]:
    """Assemble and provide MemoryService orchestrating memory lifecycle."""
    if not settings.enable_persistent_memory or memory_store is None or memory_extractor is None:
        return None
    return MemoryService(
        store=memory_store,
        extractor=memory_extractor,
        reconciler=memory_reconciler,
        retriever=memory_retriever,
        embedding_client=embedding_client,
        vector_index=vector_index,
    )


def get_context_manager(
    summary_store: SummaryStore = Depends(get_summary_store),
    summarizer: ConversationSummarizer = Depends(get_summarizer),
    settings: Settings = Depends(get_settings),
) -> ContextManager:
    """Assemble and provide ContextManager with summarization and budget settings."""
    return ContextManager(
        summary_store=summary_store,
        summarizer=summarizer,
        max_recent_messages=settings.max_recent_messages,
        enable_summarization=settings.enable_summarization,
    )


def get_agent(
    llm_client: LLMClient = Depends(get_llm_client),
    context_manager: ContextManager = Depends(get_context_manager),
    conversation_store: ConversationStore = Depends(get_conversation_store),
    memory_service: Optional[MemoryService] = Depends(get_memory_service),
    settings: Settings = Depends(get_settings),
) -> Agent:
    """Assemble and provide the Agent with its required dependencies."""
    return Agent(
        llm_client=llm_client,
        context_manager=context_manager,
        conversation_store=conversation_store,
        system_prompt=settings.default_system_prompt,
        memory_service=memory_service,
        default_user_id=settings.default_user_id,
        retrieval_limit=settings.retrieval_top_k,
        min_relevance_score=settings.retrieval_min_score,
    )


# ============================================================================
# API Endpoints
# ============================================================================


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a message to the AI Agent",
    description=(
        "Processes the user message through the Agent, injects relevant persistent memories and context, "
        "queries the local Ollama LLM, and reconciles/extracts memories in the background."
    ),
)
async def chat_endpoint(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    agent: Agent = Depends(get_agent),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """Handle chat requests from users."""
    try:
        user_id = request.user_id or settings.default_user_id
        response_text = await agent.handle_message(
            conversation_id=request.conversation_id,
            message=request.message,
            user_id=user_id,
        )

        # Trigger background memory extraction & reconciliation (zero latency penalty)
        if settings.enable_persistent_memory:
            background_tasks.add_task(
                agent.extract_and_persist_memories,
                user_id=user_id,
                conversation_id=request.conversation_id,
                user_message=request.message,
                assistant_response=response_text,
            )

        return ChatResponse(
            conversation_id=request.conversation_id,
            response=response_text,
        )

    except (LLMConnectionError, LLMModelNotFoundError, LLMTimeoutError) as exc:
        logger.error(
            "Service unavailable during chat handling for conversation '%s': %s",
            request.conversation_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except LLMError as exc:
        logger.error(
            "LLM error during chat handling for conversation '%s': %s",
            request.conversation_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while communicating with the language model.",
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected error handling message for conversation '%s'",
            request.conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred.",
        ) from exc
