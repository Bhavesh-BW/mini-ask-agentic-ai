"""Unit tests for the LLMMemoryReconciler."""

import pytest
from unittest.mock import AsyncMock

from app.agent.llm import LLMClient
from app.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    MemoryType,
    ReconciliationAction,
)
from app.memory.reconciler import LLMMemoryReconciler


class MockLLMClient(LLMClient):
    """Mock LLM client for testing reconciler."""

    def __init__(self, response_text: str = "") -> None:
        self.response_text = response_text
        self.generate_mock = AsyncMock(return_value=response_text)

    async def generate(self, system_prompt: str, messages: list) -> str:
        return await self.generate_mock(system_prompt=system_prompt, messages=messages)


@pytest.mark.asyncio
async def test_reconciler_returns_noop_for_semantic_duplicate() -> None:
    """Test that paraphrased/rephrased memories resolve to NOOP with the matching target_id."""
    json_response = """
    {
      "action": "NOOP",
      "target_id": "mem-100",
      "reason": "Candidate states the same goal as existing memory mem-100."
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-100",
            user_id="u1",
            content="User is learning Agentic AI.",
            memory_type=MemoryType.GOAL,
        )
    ]
    candidate = MemoryCandidate(
        content="The user's goal is to learn about Agentic AI.",
        memory_type=MemoryType.GOAL,
        importance=4,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.NOOP
    assert decision.target_id == "mem-100"


@pytest.mark.asyncio
async def test_reconciler_returns_update_for_user_profile_name_change() -> None:
    """Test that changing user name from Bhavesh to Rahul resolves to UPDATE with clean canonical updated_content."""
    json_response = """
    {
      "action": "UPDATE",
      "target_id": "mem-name-01",
      "updated_content": "User's name is Rahul.",
      "reason": "User changed name from Bhavesh to Rahul."
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-name-01",
            user_id="u1",
            content="User's name is Bhavesh.",
            memory_type=MemoryType.USER_PROFILE,
        )
    ]
    candidate = MemoryCandidate(
        content="User's name is Rahul.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.UPDATE
    assert decision.target_id == "mem-name-01"
    assert decision.updated_content == "User's name is Rahul."


@pytest.mark.asyncio
async def test_reconciler_returns_noop_for_same_name_paraphrase() -> None:
    """Test that a same-name paraphrase (The user is called Bhavesh) resolves to NOOP."""
    json_response = """
    {
      "action": "NOOP",
      "target_id": "mem-name-01",
      "reason": "Both state the user's name as Bhavesh."
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-name-01",
            user_id="u1",
            content="User's name is Bhavesh.",
            memory_type=MemoryType.USER_PROFILE,
        )
    ]
    candidate = MemoryCandidate(
        content="The user is called Bhavesh.",
        memory_type=MemoryType.USER_PROFILE,
        importance=5,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.NOOP
    assert decision.target_id == "mem-name-01"


@pytest.mark.asyncio
async def test_reconciler_returns_update_for_contradiction() -> None:
    """Test that contradictory or updated preferences resolve to UPDATE with old target_id."""
    json_response = """
    {
      "action": "UPDATE",
      "target_id": "mem-200",
      "updated_content": "User prefers Go for new backend services.",
      "reason": "Candidate updates language preference from Python to Go."
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-200",
            user_id="u1",
            content="User prefers Python.",
            memory_type=MemoryType.PREFERENCE,
        )
    ]
    candidate = MemoryCandidate(
        content="User prefers Go for new backend services.",
        memory_type=MemoryType.PREFERENCE,
        importance=4,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.UPDATE
    assert decision.target_id == "mem-200"
    assert decision.updated_content == "User prefers Go for new backend services."


@pytest.mark.asyncio
async def test_reconciler_returns_add_for_distinct_compatible_facts() -> None:
    """False-positive prevention: Distinct, compatible facts in the same category must be ADD."""
    json_response = """
    {
      "action": "ADD",
      "target_id": null,
      "reason": "Docker preference is distinct and compatible with Python preference."
    }
    """
    mock_llm = MockLLMClient(response_text=json_response)
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-300",
            user_id="u1",
            content="User prefers Python.",
            memory_type=MemoryType.PREFERENCE,
        )
    ]
    candidate = MemoryCandidate(
        content="User prefers Docker for containerization.",
        memory_type=MemoryType.PREFERENCE,
        importance=3,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.ADD
    assert decision.target_id is None


@pytest.mark.asyncio
async def test_reconciler_fallback_on_invalid_json() -> None:
    """Test that malformed JSON from the LLM safely falls back to ADD."""
    mock_llm = MockLLMClient(response_text="Not valid JSON at all")
    reconciler = LLMMemoryReconciler(llm_client=mock_llm)

    existing = [
        MemoryRecord(
            id="mem-400",
            user_id="u1",
            content="User prefers Python.",
            memory_type=MemoryType.PREFERENCE,
        )
    ]
    candidate = MemoryCandidate(
        content="User prefers Linux.",
        memory_type=MemoryType.PREFERENCE,
    )

    decision = await reconciler.reconcile(candidate=candidate, existing_memories=existing)

    assert decision.action == ReconciliationAction.ADD
