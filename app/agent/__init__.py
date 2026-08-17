"""Agent module containing Agent core, models, and LLM abstractions."""

import importlib
from typing import Any

__all__ = [
    "Agent",
    "LLMClient",
    "OllamaLLMClient",
    "ChatRequest",
    "ChatResponse",
    "ChatMessage",
    "HealthResponse",
]

_EXPORTS = {
    "Agent": "app.agent.agent",
    "LLMClient": "app.agent.llm",
    "OllamaLLMClient": "app.agent.llm",
    "ChatMessage": "app.agent.models",
    "ChatRequest": "app.agent.models",
    "ChatResponse": "app.agent.models",
    "HealthResponse": "app.agent.models",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
