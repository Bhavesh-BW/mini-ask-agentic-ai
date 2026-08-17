"""Memory management package for persistent storage, normalization, reconciliation, vector indexing, and retrieval."""

import importlib
from typing import Any

__all__ = [
    "MemoryType",
    "MemoryRecord",
    "MemoryCandidate",
    "MemoryExtractionResult",
    "MemoryResponse",
    "ReconciliationAction",
    "ReconciliationDecision",
    "ReindexResponse",
    "MemoryScoreBreakdown",
    "ScoredMemoryRecord",
    "RetrievalDiagnostics",
    "normalize_memory_text",
    "extract_memory_tokens",
    "is_exact_normalized_match",
    "EmbeddingClient",
    "OllamaEmbeddingClient",
    "MockEmbeddingClient",
    "EmbeddingError",
    "EmbeddingConnectionError",
    "EmbeddingModelNotFoundError",
    "EmbeddingTimeoutError",
    "VectorIndex",
    "QdrantMemoryIndex",
    "InMemoryVectorIndex",
    "VectorIndexError",
    "VectorIndexConnectionError",
    "MemoryStore",
    "InMemoryMemoryStore",
    "PostgresMemoryStore",
    "MemoryExtractor",
    "LLMMemoryExtractor",
    "MemoryReconciler",
    "LLMMemoryReconciler",
    "MemoryRetriever",
    "DeterministicMemoryRetriever",
    "InMemoryMemoryRetriever",
    "PostgresMemoryRetriever",
    "VectorMemoryRetriever",
    "HybridMemoryRetriever",
    "MemoryService",
]

_EXPORTS = {
    # models
    "MemoryType": "app.memory.models",
    "MemoryRecord": "app.memory.models",
    "MemoryCandidate": "app.memory.models",
    "MemoryExtractionResult": "app.memory.models",
    "MemoryResponse": "app.memory.models",
    "ReconciliationAction": "app.memory.models",
    "ReconciliationDecision": "app.memory.models",
    "ReindexResponse": "app.memory.models",
    "MemoryScoreBreakdown": "app.memory.models",
    "ScoredMemoryRecord": "app.memory.models",
    "RetrievalDiagnostics": "app.memory.models",
    # normalizer
    "normalize_memory_text": "app.memory.normalizer",
    "extract_memory_tokens": "app.memory.normalizer",
    "is_exact_normalized_match": "app.memory.normalizer",
    # embedding
    "EmbeddingClient": "app.memory.embedding",
    "OllamaEmbeddingClient": "app.memory.embedding",
    "MockEmbeddingClient": "app.memory.embedding",
    "EmbeddingError": "app.memory.embedding",
    "EmbeddingConnectionError": "app.memory.embedding",
    "EmbeddingModelNotFoundError": "app.memory.embedding",
    "EmbeddingTimeoutError": "app.memory.embedding",
    # vector_index
    "VectorIndex": "app.memory.vector_index",
    "QdrantMemoryIndex": "app.memory.vector_index",
    "InMemoryVectorIndex": "app.memory.vector_index",
    "VectorIndexError": "app.memory.vector_index",
    "VectorIndexConnectionError": "app.memory.vector_index",
    # store
    "MemoryStore": "app.memory.store",
    "InMemoryMemoryStore": "app.memory.store",
    "PostgresMemoryStore": "app.memory.store",
    # extractor
    "MemoryExtractor": "app.memory.extractor",
    "LLMMemoryExtractor": "app.memory.extractor",
    # reconciler
    "MemoryReconciler": "app.memory.reconciler",
    "LLMMemoryReconciler": "app.memory.reconciler",
    # retriever
    "MemoryRetriever": "app.memory.retriever",
    "DeterministicMemoryRetriever": "app.memory.retriever",
    "InMemoryMemoryRetriever": "app.memory.retriever",
    "PostgresMemoryRetriever": "app.memory.retriever",
    "VectorMemoryRetriever": "app.memory.retriever",
    "HybridMemoryRetriever": "app.memory.retriever",
    # service
    "MemoryService": "app.memory.service",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
