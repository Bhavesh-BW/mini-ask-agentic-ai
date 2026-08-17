"""Unit tests for the LLMConversationSummarizer."""

import pytest
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.agent.models import ChatMessage
from app.context.summarizer import LLMConversationSummarizer


class MockLLMClient(LLMClient):
    """Mock LLM client implementation for testing."""

    def __init__(self, response_text: str = "Mocked summary") -> None:
        self.response_text = response_text
        self.generate_mock = AsyncMock(return_value=response_text)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)


@pytest.mark.asyncio
async def test_summarizer_first_batch_of_messages() -> None:
    """Test initial summarization without an existing summary."""
    mock_llm = MockLLMClient(response_text="The user introduced themselves as Bhavesh.")
    summarizer = LLMConversationSummarizer(llm_client=mock_llm)

    messages = [
        ChatMessage(role="user", content="My name is Bhavesh."),
        ChatMessage(role="assistant", content="Hello Bhavesh! How can I help?"),
    ]

    result = await summarizer.summarize(existing_summary=None, new_messages_to_summarize=messages)

    assert result == "The user introduced themselves as Bhavesh."
    mock_llm.generate_mock.assert_awaited_once()
    call_args = mock_llm.generate_mock.call_args.kwargs
    prompt_content = call_args["messages"][0]["content"]
    assert "User: My name is Bhavesh." in prompt_content
    assert "Assistant: Hello Bhavesh! How can I help?" in prompt_content
    assert "Conversation turns to summarize:" in prompt_content


@pytest.mark.asyncio
async def test_summarizer_incremental_update() -> None:
    """Test incremental summarization combining existing summary with new turns."""
    mock_llm = MockLLMClient(response_text="Bhavesh works on AI and lives in Pune.")
    summarizer = LLMConversationSummarizer(llm_client=mock_llm)

    new_messages = [
        ChatMessage(role="user", content="I live in Pune and work on AI."),
        ChatMessage(role="assistant", content="That sounds exciting!"),
    ]

    result = await summarizer.summarize(
        existing_summary="The user is Bhavesh.",
        new_messages_to_summarize=new_messages,
    )

    assert result == "Bhavesh works on AI and lives in Pune."
    mock_llm.generate_mock.assert_awaited_once()
    call_args = mock_llm.generate_mock.call_args.kwargs
    prompt_content = call_args["messages"][0]["content"]
    assert "Existing summary of earlier conversation:\nThe user is Bhavesh." in prompt_content
    assert "User: I live in Pune and work on AI." in prompt_content
