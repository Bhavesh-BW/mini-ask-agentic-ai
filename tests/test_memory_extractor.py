"""Unit tests for the LLMMemoryExtractor."""

import pytest
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.memory.extractor import LLMMemoryExtractor
from app.memory.models import MemoryType


class MockLLMClient(LLMClient):
    """Mock LLM client for extractor testing."""

    def __init__(self, response_text: str = '{"memories": []}') -> None:
        self.response_text = response_text
        self.generate_mock = AsyncMock(return_value=response_text)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)


@pytest.mark.asyncio
async def test_extractor_parses_valid_candidates() -> None:
    """Test extracting memory candidates from structured JSON LLM output."""
    json_response = """
    {
      "memories": [
        {
          "content": "User's name is Bhavesh.",
          "memory_type": "USER_PROFILE",
          "importance": 5,
          "confidence": 1.0
        },
        {
          "content": "User is building mini-ask-agentic-ai.",
          "memory_type": "PROJECT",
          "importance": 4,
          "confidence": 0.9
        }
      ]
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    extractor = LLMMemoryExtractor(llm_client=mock_llm)

    candidates = await extractor.extract_memories(
        user_message="My name is Bhavesh and I am building mini-ask-agentic-ai.",
        assistant_response="Hello Bhavesh! Great project.",
    )

    assert len(candidates) == 2
    assert candidates[0].content == "User's name is Bhavesh."
    assert candidates[0].memory_type == MemoryType.USER_PROFILE
    assert candidates[0].importance == 5
    assert candidates[1].content == "User is building mini-ask-agentic-ai."
    assert candidates[1].memory_type == MemoryType.PROJECT


@pytest.mark.asyncio
async def test_extractor_handles_markdown_wrapped_json() -> None:
    """Test extractor when LLM returns JSON wrapped in markdown code blocks."""
    json_response = """```json
    {
      "memories": [
        {
          "content": "User prefers Python.",
          "memory_type": "PREFERENCE",
          "importance": 3,
          "confidence": 1.0
        }
      ]
    }
    ```"""
    mock_llm = MockLLMClient(response_text=json_response)
    extractor = LLMMemoryExtractor(llm_client=mock_llm)

    candidates = await extractor.extract_memories(
        user_message="I prefer Python for AI projects.",
        assistant_response="Python is a great choice.",
    )

    assert len(candidates) == 1
    assert candidates[0].content == "User prefers Python."
    assert candidates[0].memory_type == MemoryType.PREFERENCE


@pytest.mark.asyncio
async def test_extractor_handles_malformed_json_gracefully() -> None:
    """Test extractor returns empty list on invalid JSON without throwing."""
    mock_llm = MockLLMClient(response_text="Not valid JSON at all")
    extractor = LLMMemoryExtractor(llm_client=mock_llm)

    candidates = await extractor.extract_memories(
        user_message="Tell me a joke.",
        assistant_response="Why did the chicken cross the road?",
    )

    assert candidates == []
