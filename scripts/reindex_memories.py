"""Standalone maintenance script to index PostgreSQL memories into Qdrant.

Usage:
    python scripts/reindex_memories.py [--user-id USER_ID] [--batch-size BATCH_SIZE]
"""

import argparse
import asyncio
import logging
import sys
import asyncpg
import httpx

from app.config import get_settings
from app.memory.embedding import OllamaEmbeddingClient
from app.memory.service import MemoryService
from app.memory.store import PostgresMemoryStore
from app.memory.vector_index import QdrantMemoryIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reindex")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Index authoritative PostgreSQL memories into Qdrant.")
    parser.add_argument("--user-id", type=str, default=None, help="Filter by specific user ID.")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for embedding & indexing.")
    args = parser.parse_args()

    settings = get_settings()

    logger.info("==================================================")
    logger.info("Mini Ask Agentic AI - Qdrant Memory Re-Indexing Utility")
    logger.info("==================================================")
    logger.info("Ollama Base URL:   %s", settings.embedding_base_url)
    logger.info("Embedding Model:   %s", settings.embedding_model)
    logger.info("Qdrant URL:        %s", settings.qdrant_url)
    logger.info("Qdrant Collection: %s", settings.qdrant_collection)
    logger.info("Postgres Host:     %s:%d (%s)", settings.postgres_host, settings.postgres_port, settings.postgres_db)

    # 1. Initialize and probe Embedding Client
    http_client = httpx.AsyncClient(timeout=settings.embedding_timeout_seconds)
    embedding_client = OllamaEmbeddingClient(
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        timeout=settings.embedding_timeout_seconds,
        http_client=http_client,
    )

    try:
        dim = await embedding_client.validate_connection()
        logger.info("Successfully connected to Ollama! Embedding dimension: %d", dim)
    except Exception as exc:
        logger.error("Failed to connect to Ollama embedding server: %s", exc)
        await http_client.aclose()
        sys.exit(1)

    # 2. Initialize Qdrant and ensure collection exists
    vector_index = QdrantMemoryIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        timeout=settings.qdrant_timeout_seconds,
        api_key=settings.qdrant_api_key,
        http_client=http_client,
    )

    try:
        await vector_index.ensure_collection(dimension=dim)
        logger.info("Qdrant collection '%s' is ready (dimension=%d).", settings.qdrant_collection, dim)
    except Exception as exc:
        logger.error("Failed to initialize Qdrant collection: %s", exc)
        await http_client.aclose()
        sys.exit(1)

    # 3. Connect to PostgreSQL
    try:
        pool = await asyncpg.create_pool(
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password if settings.postgres_password else None,
            min_size=1,
            max_size=5,
        )
    except Exception as exc:
        logger.error("Failed to connect to PostgreSQL: %s", exc)
        await http_client.aclose()
        sys.exit(1)

    # 4. Re-index memories via MemoryService
    store = PostgresMemoryStore(pool=pool)
    service = MemoryService(
        store=store,
        extractor=None,  # type: ignore
        embedding_client=embedding_client,
        vector_index=vector_index,
    )

    try:
        processed, succeeded, failed = await service.reindex_memories(
            user_id=args.user_id,
            batch_size=args.batch_size,
        )
        logger.info("==================================================")
        logger.info("Re-Indexing Summary:")
        logger.info("  Total Processed: %d", processed)
        logger.info("  Total Succeeded: %d", succeeded)
        logger.info("  Total Failed:    %d", failed)
        logger.info("==================================================")
    finally:
        await pool.close()
        await http_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
