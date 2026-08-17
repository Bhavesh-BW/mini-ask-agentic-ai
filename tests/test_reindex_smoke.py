"""Smoke test verifying clean imports and absence of circular dependencies in scripts and packages."""

import importlib
import pytest


def test_import_reindex_memories_module() -> None:
    """Ensure scripts.reindex_memories module imports without circular dependency errors."""
    mod = importlib.import_module("scripts.reindex_memories")
    assert hasattr(mod, "main")


def test_lazy_imports_app_agent_package() -> None:
    """Ensure app.agent package exposes all public exports via PEP 562 lazy attribute access."""
    agent_pkg = importlib.import_module("app.agent")
    
    assert hasattr(agent_pkg, "Agent")
    assert hasattr(agent_pkg, "LLMClient")
    assert hasattr(agent_pkg, "OllamaLLMClient")
    assert hasattr(agent_pkg, "ChatMessage")
    assert hasattr(agent_pkg, "ChatRequest")
    assert hasattr(agent_pkg, "ChatResponse")
    assert hasattr(agent_pkg, "HealthResponse")

    with pytest.raises(AttributeError, match="has no attribute 'NonExistent'"):
        _ = getattr(agent_pkg, "NonExistent")


def test_lazy_imports_app_memory_package() -> None:
    """Ensure app.memory package exposes all public exports via PEP 562 lazy attribute access."""
    memory_pkg = importlib.import_module("app.memory")

    assert hasattr(memory_pkg, "MemoryRecord")
    assert hasattr(memory_pkg, "MemoryType")
    assert hasattr(memory_pkg, "MemoryService")
    assert hasattr(memory_pkg, "MemoryExtractor")
    assert hasattr(memory_pkg, "MemoryReconciler")
    assert hasattr(memory_pkg, "MemoryRetriever")
    assert hasattr(memory_pkg, "VectorMemoryRetriever")
    assert hasattr(memory_pkg, "HybridMemoryRetriever")
    assert hasattr(memory_pkg, "QdrantMemoryIndex")
    assert hasattr(memory_pkg, "OllamaEmbeddingClient")

    with pytest.raises(AttributeError, match="has no attribute 'NonExistent'"):
        _ = getattr(memory_pkg, "NonExistent")


def test_lazy_imports_app_context_package() -> None:
    """Ensure app.context package exposes all public exports via PEP 562 lazy attribute access."""
    context_pkg = importlib.import_module("app.context")

    assert hasattr(context_pkg, "ContextManager")
    assert hasattr(context_pkg, "ConversationStore")
    assert hasattr(context_pkg, "SummaryStore")
    assert hasattr(context_pkg, "ConversationSummarizer")

    with pytest.raises(AttributeError, match="has no attribute 'NonExistent'"):
        _ = getattr(context_pkg, "NonExistent")
