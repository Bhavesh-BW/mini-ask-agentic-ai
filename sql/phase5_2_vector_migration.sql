-- ============================================================================
-- Mini Ask Agentic AI - Phase 5.2 Migration: Semantic / Vector Storage
-- Database: PostgreSQL 14+ with pgvector extension
-- ============================================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Add embedding and metadata columns to memories table
-- Default dimension for nomic-embed-text is 768.
ALTER TABLE memories 
    ADD COLUMN IF NOT EXISTS embedding vector(768),
    ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(64),
    ADD COLUMN IF NOT EXISTS embedded_at TIMESTAMP WITH TIME ZONE;

-- 3. Create HNSW Index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw 
    ON memories USING hnsw (embedding vector_cosine_ops)
    WHERE is_active = TRUE AND embedding IS NOT NULL;
