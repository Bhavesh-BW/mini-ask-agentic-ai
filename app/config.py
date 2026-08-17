"""Centralized configuration management for mini-ask-agentic-ai."""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application Information
    app_name: str = "mini-ask-agentic-ai"
    app_env: str = "development"
    log_level: str = "INFO"

    # Ollama Local LLM Configuration (Chat Generation)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = 60.0

    # Default Agent Behavior
    default_system_prompt: str = (
        "You are a helpful AI assistant. "
        "Answer the user's questions clearly and accurately. "
        "If you are unsure, say so."
    )

    # Context Window & Summarization Management (Phase 3)
    max_recent_messages: int = 4
    enable_summarization: bool = True

    # Persistent Memory Configuration (PostgreSQL Authoritative Store)
    # NOTE: default_user_id provides educational data partitioning; it is NOT authentication/authorization.
    enable_persistent_memory: bool = True
    default_user_id: str = "default_user"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "mini_ask_agentic_ai"
    postgres_user: str = "postgres"
    postgres_password: str = ""
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 10

    # Memory Retrieval Strategy (Default: deterministic)
    memory_retrieval_mode: str = "deterministic"  # "deterministic" | "vector" | "hybrid"

    # Deterministic Multi-Factor Scoring Weights (Phase 5)
    retrieval_top_k: int = 5
    retrieval_min_score: float = 0.20
    retrieval_weight_text: float = 0.50
    retrieval_weight_profile: float = 0.20
    retrieval_weight_importance: float = 0.15
    retrieval_weight_recency: float = 0.15
    retrieval_recency_decay_lambda: float = 0.05

    # Qdrant Semantic Vector Index Configuration (Phase 5.2)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "mini_ask_memory"
    qdrant_timeout_seconds: float = 10.0
    qdrant_api_key: Optional[str] = None

    # Ollama Dense Embedding Configuration (Phase 5.2)
    embedding_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = 768
    embedding_timeout_seconds: float = 30.0

    # Vector & Hybrid Retrieval Parameters (Phase 5.2)
    retrieval_vector_min_similarity: float = 0.40
    retrieval_hybrid_weight_vector: float = 0.50
    retrieval_hybrid_weight_lexical: float = 0.25


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of the application settings."""
    return Settings()
