-- ============================================================================
-- Mini Ask Agentic AI - Phase 5 Migration: Full-Text Search Index
-- Database: PostgreSQL 14+
-- ============================================================================

-- Create GIN index for deterministic PostgreSQL Full-Text Search
CREATE INDEX IF NOT EXISTS idx_memories_fts 
    ON memories USING gin(to_tsvector('english', content));
