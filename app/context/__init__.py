"""Context management module."""

import importlib
from typing import Any

__all__ = [
    "ContextManager",
    "ConversationStore",
    "InMemoryConversationStore",
    "ConversationSummary",
    "SummaryStore",
    "InMemorySummaryStore",
    "ConversationSummarizer",
    "LLMConversationSummarizer",
]

_EXPORTS = {
    "ContextManager": "app.context.context_manager",
    "ConversationStore": "app.context.conversation_store",
    "InMemoryConversationStore": "app.context.conversation_store",
    "ConversationSummary": "app.context.summary_store",
    "SummaryStore": "app.context.summary_store",
    "InMemorySummaryStore": "app.context.summary_store",
    "ConversationSummarizer": "app.context.summarizer",
    "LLMConversationSummarizer": "app.context.summarizer",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
