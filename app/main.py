"""FastAPI application entry point for mini-ask-agentic-ai."""

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, status
import asyncpg
import httpx

from app.agent.models import HealthResponse
from app.api.routes.chat import router as chat_router
from app.api.routes.memories import router as memories_router
from app.config import get_settings
from app.context.conversation_store import InMemoryConversationStore
from app.context.summary_store import InMemorySummaryStore
from app.memory.embedding import EmbeddingClient, OllamaEmbeddingClient
from app.memory.retriever import (
    DeterministicMemoryRetriever,
    HybridMemoryRetriever,
    InMemoryMemoryRetriever,
    MemoryRetriever,
    PostgresMemoryRetriever,
    VectorMemoryRetriever,
)
from app.memory.store import InMemoryMemoryStore, PostgresMemoryStore
from app.memory.vector_index import InMemoryVectorIndex, QdrantMemoryIndex, VectorIndex


# ============================================================================
# Logging Configuration
# ============================================================================

def configure_logging(log_level: str = "INFO") -> None:
    """Configure structured console logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("mini_ask_agentic_ai")


def build_retriever(
    mode: str,
    store,
    pool: Optional[asyncpg.Pool],
    embedding_client: EmbeddingClient,
    vector_index: VectorIndex,
    settings,
) -> MemoryRetriever:
    """Construct concrete MemoryRetriever implementation based on configuration."""
    det_retriever = (
        PostgresMemoryRetriever(pool=pool, settings=settings)
        if pool is not None
        else InMemoryMemoryRetriever(store=store, settings=settings)
    )

    vec_retriever = VectorMemoryRetriever(
        vector_index=vector_index,
        embedding_client=embedding_client,
        store=store,
        settings=settings,
    )

    if mode == "vector":
        logger.info("Configured VectorMemoryRetriever (Qdrant + %s)", "Postgres" if pool else "InMemory")
        return vec_retriever
    elif mode == "hybrid":
        logger.info("Configured HybridMemoryRetriever (Qdrant + %s FTS)", "Postgres" if pool else "InMemory")
        return HybridMemoryRetriever(
            deterministic_retriever=det_retriever,
            vector_retriever=vec_retriever,
            settings=settings,
        )
    else:
        logger.info("Configured DeterministicMemoryRetriever (%s)", "Postgres" if pool else "InMemory")
        return det_retriever


# ============================================================================
# Application Lifespan (Resource Management)
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application resources (HTTP client, Embedding client, Vector Index, Stores, Retrievers)."""
    logger.info("Initializing %s in %s mode...", settings.app_name, settings.app_env)
    
    # 1. Create shared AsyncClient for outgoing Ollama & Qdrant requests
    http_client = httpx.AsyncClient(timeout=settings.ollama_timeout_seconds)
    app.state.http_client = http_client

    # 2. Initialize in-memory conversation and summary stores
    app.state.conversation_store = InMemoryConversationStore()
    app.state.summary_store = InMemorySummaryStore()

    # 3. Initialize EmbeddingClient
    embedding_client = OllamaEmbeddingClient(
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        timeout=settings.embedding_timeout_seconds,
        http_client=http_client,
    )
    app.state.embedding_client = embedding_client

    # 4. Initialize VectorIndex (Qdrant)
    vector_index = QdrantMemoryIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        timeout=settings.qdrant_timeout_seconds,
        api_key=settings.qdrant_api_key,
        http_client=http_client,
    )
    app.state.vector_index = vector_index

    # 5. Initialize MemoryStore (PostgreSQL Authoritative Store)
    db_pool: Optional[asyncpg.Pool] = None
    if settings.enable_persistent_memory:
        try:
            logger.info(
                "Connecting to PostgreSQL at %s:%d (db=%s, user=%s)...",
                settings.postgres_host,
                settings.postgres_port,
                settings.postgres_db,
                settings.postgres_user,
            )
            db_pool = await asyncpg.create_pool(
                host=settings.postgres_host,
                port=settings.postgres_port,
                database=settings.postgres_db,
                user=settings.postgres_user,
                password=settings.postgres_password if settings.postgres_password else None,
                min_size=settings.postgres_pool_min_size,
                max_size=settings.postgres_pool_max_size,
                timeout=5.0,
            )
            app.state.db_pool = db_pool
            pg_store = PostgresMemoryStore(pool=db_pool)
            app.state.memory_store = pg_store
            app.state.memory_retriever = build_retriever(
                mode=settings.memory_retrieval_mode,
                store=pg_store,
                pool=db_pool,
                embedding_client=embedding_client,
                vector_index=vector_index,
                settings=settings,
            )
            logger.info("Connected to PostgreSQL successfully. Store & Retriever initialized.")
        except Exception as exc:
            logger.warning(
                "Could not connect to PostgreSQL (%s). Falling back to InMemoryMemoryStore.",
                exc,
            )
            app.state.db_pool = None
            in_mem_store = InMemoryMemoryStore()
            app.state.memory_store = in_mem_store
            app.state.memory_retriever = build_retriever(
                mode=settings.memory_retrieval_mode,
                store=in_mem_store,
                pool=None,
                embedding_client=embedding_client,
                vector_index=vector_index,
                settings=settings,
            )
    else:
        app.state.db_pool = None
        app.state.memory_store = None
        app.state.memory_retriever = None

    logger.info(
        "Configured Ollama backend: base_url=%s, chat_model=%s, embed_model=%s, qdrant=%s, retrieval_mode=%s",
        settings.ollama_base_url,
        settings.ollama_model,
        settings.embedding_model,
        settings.qdrant_url,
        settings.memory_retrieval_mode,
    )

    yield

    # Graceful shutdown
    logger.info("Shutting down resources...")
    if db_pool is not None:
        logger.info("Closing PostgreSQL connection pool...")
        await db_pool.close()
    await http_client.aclose()
    logger.info("Application shutdown complete.")


# ============================================================================
# Application Factory
# ============================================================================

app = FastAPI(
    title="Mini Ask Agentic AI",
    description="Educational reference architecture for a local Agentic AI system built from scratch.",
    version="0.5.2",
    lifespan=lifespan,
)

# Register routes
app.include_router(chat_router)
app.include_router(memories_router)


# ============================================================================
# Health Check Endpoint
# ============================================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["Health"],
    summary="Health check",
    description="Returns the current operational status of the service.",
)
async def health_check() -> HealthResponse:
    """Check service health status."""
    return HealthResponse(status="ok")
