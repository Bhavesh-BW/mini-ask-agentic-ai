-- ============================================================================
-- Mini Ask Agentic AI - Complete Schema (Phases 4, 4.1, 5, & 5.2)
-- Database: PostgreSQL 14+ with pgvector
-- ============================================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create Enum for Memory Categories
DO $$ BEGIN
    CREATE TYPE memory_type_enum AS ENUM (
        'USER_PROFILE',
        'PREFERENCE',
        'GOAL',
        'PROJECT',
        'FACT'
    );
EXCEPTION
    WHEN duplicate_object THEN null;
END $$;

-- 3. Create Memories Table with Full Vector & Text Search Support
CREATE TABLE IF NOT EXISTS memories (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    content TEXT NOT NULL,
    normalized_content TEXT,
    memory_type memory_type_enum NOT NULL,
    importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence BETWEEN 0.0 AND 1.0),
    source_conversation_id VARCHAR(64),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    
    -- Phase 5.2: Vector Storage & Metadata (nomic-embed-text = 768 dimensions)
    embedding vector(768),
    embedding_model VARCHAR(64),
    embedded_at TIMESTAMP WITH TIME ZONE
);

-- 4. Structured & B-Tree Indexes
CREATE INDEX IF NOT EXISTS idx_memories_user_active 
    ON memories(user_id, is_active);

CREATE INDEX IF NOT EXISTS idx_memories_user_type_active 
    ON memories(user_id, memory_type, is_active);

CREATE INDEX IF NOT EXISTS idx_memories_user_norm_active 
    ON memories(user_id, memory_type, normalized_content, is_active);

CREATE INDEX IF NOT EXISTS idx_memories_created_at 
    ON memories(created_at DESC);

-- 5. Full-Text Search GIN Index (Phase 5)
CREATE INDEX IF NOT EXISTS idx_memories_fts 
    ON memories USING gin(to_tsvector('english', content));

-- 6. HNSW Cosine Similarity Vector Index (Phase 5.2)
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw 
    ON memories USING hnsw (embedding vector_cosine_ops)
    WHERE is_active = TRUE AND embedding IS NOT NULL;
