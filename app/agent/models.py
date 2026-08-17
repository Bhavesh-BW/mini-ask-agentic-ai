"""Pydantic models for API requests, responses, and domain data structures."""

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming chat request payload."""

    conversation_id: str = Field(
        ...,
        description="Unique identifier for the conversation session.",
        examples=["conversation-001"],
    )
    message: str = Field(
        ...,
        description="User message content. Cannot be blank.",
        examples=["What is Agentic AI?"],
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Educational user partition identifier for persistent memory. (NOT authentication/authorization).",
        examples=["default_user"],
    )

    @field_validator("message")
    @classmethod
    def validate_message_not_empty(cls, value: str) -> str:
        """Validate that message is non-empty after stripping leading/trailing whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or contain only whitespace.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id_not_empty(cls, value: str) -> str:
        """Validate that conversation_id is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation ID cannot be empty or contain only whitespace.")
        return cleaned


class ChatResponse(BaseModel):
    """Outgoing chat response payload."""

    conversation_id: str = Field(
        ...,
        description="Unique identifier for the conversation session.",
        examples=["conversation-001"],
    )
    response: str = Field(
        ...,
        description="Agent-generated response text.",
    )


class ChatMessage(BaseModel):
    """Internal message representation for LLM context."""

    role: str = Field(
        ...,
        description="Role of the message author (e.g., 'system', 'user', 'assistant').",
    )
    content: str = Field(
        ...,
        description="Text content of the message.",
    )


class HealthResponse(BaseModel):
    """Service health status response."""

    status: str = Field(
        default="ok",
        description="Current health status of the service.",
    )
