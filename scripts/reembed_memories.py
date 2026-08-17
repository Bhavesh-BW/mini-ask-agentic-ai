"""Standalone maintenance script to backfill vector embeddings for stored memories.

Usage:
    python scripts/reembed_memories.py [--user-id USER_ID] [--batch-size BATCH_SIZE]
"""

import argparse
import asyncio
import logging
import sys
import asyncpg

from app.config import get_settings
from app.memory.embedding import OllamaEmbeddingClient
from app.memory.service import MemoryService
from app.memory.store import PostgresMemoryStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reembed")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill vector embeddings for stored memories.")
    parser.add_argument("--user-id", type=str, default=None, help="Filter by specific user ID.")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for embedding generation.")
    args = parser.parse_args()

    settings = get_settings()

    logger.info("==================================================")
    logger.info("Mini Ask Agentic AI - Memory Re-Embedding Utility")
    logger.info("==================================================")
    logger.info("Ollama Base URL: %s", settings.embedding_base_url)
    logger.info("Target Model:    %s", settings.embedding_model)
    logger.info("Postgres Host:   %s:%d (%s)", settings.postgres_host, settings.postgres_port, settings.postgres_db)

    # 1. Initialize and probe Embedding Client
    embedding_client = OllamaEmbeddingClient(
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        timeout=settings.embedding_timeout_seconds,
    )

    try:
        dim = await embedding_client.validate_connection()
        logger.info("Successfully connected to Ollama! Embedding dimension: %d", dim)
    except Exception as exc:
        logger.error("Failed to connect to Ollama embedding server: %s", exc)
        sys.exit(1)

    # 2. Connect to PostgreSQL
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
        sys.exit(1)

    # 3. Re-embed memories via MemoryService
    store = PostgresMemoryStore(pool=pool)
    service = MemoryService(
        store=store,
        extractor=None,  # type: ignore
        embedding_client=embedding_client,
    )

    try:
        examined, embedded, failed = await service.reembed_memories(
            user_id=args.user_id,
            batch_size=args.batch_size,
        )
        logger.info("==================================================")
        logger.info("Re-Embedding Summary:")
        logger.info("  Total Examined: %d", examined)
        logger.info("  Total Embedded: %d", embedded)
        logger.info("  Total Failed:   %d", failed)
        logger.info("==================================================")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
