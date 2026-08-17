"""Semantic memory reconciliation abstraction and LLM implementation."""

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import List

from app.agent.llm import LLMClient
from app.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    ReconciliationAction,
    ReconciliationDecision,
)

logger = logging.getLogger(__name__)

MEMORY_RECONCILER_SYSTEM_PROMPT = """You are an intelligent memory reconciler for an AI Agent.
Your job is to compare a NEW candidate memory against a list of EXISTING active memories belonging to the SAME user and category, and decide how to reconcile it.

RECONCILIATION ACTIONS:
1. NOOP:
   - The candidate states the SAME underlying fact, name, preference, or goal as an existing memory, even if rephrased or expressed with slight stylistic variations.
   - Examples of NOOP:
     Existing: "User's name is Bhavesh."
     Candidate: "The user is called Bhavesh."
     -> Action: NOOP, target_id: <existing id>

     Existing: "User is learning Agentic AI."
     Candidate: "The user's goal is to learn about Agentic AI."
     -> Action: NOOP, target_id: <existing id>

2. UPDATE:
   - The candidate UPDATES, REPLACES, or CONTRADICTS an existing memory.
   - For single-value or mutually exclusive attributes (such as user names, current residence, or primary tool choices), a DIFFERENT value is ALWAYS an UPDATE, NEVER a NOOP.
   - Examples of UPDATE:
     Existing: "User's name is Bhavesh."
     Candidate: "User's name is Rahul."
     -> Action: UPDATE, target_id: <existing id>, updated_content: "User's name is Rahul."

     Existing: "User prefers PostgreSQL."
     Candidate: "User prefers SQLite for local storage."
     -> Action: UPDATE, target_id: <existing id>, updated_content: "User prefers SQLite for local storage."

     Existing: "User lives in Pune."
     Candidate: "User moved to Mumbai."
     -> Action: UPDATE, target_id: <existing id>, updated_content: "User lives in Mumbai."

3. ADD:
   - The candidate is a distinct, non-conflicting, independent fact that should be stored alongside existing memories.
   - Examples of ADD:
     Existing: "User prefers Python."
     Candidate: "User prefers Docker for containerization."
     -> Action: ADD, target_id: null

CRITICAL DECISION RULES:
- MUTUALLY EXCLUSIVE ATTRIBUTES: A user can only have one primary name. If an existing memory says "User's name is Bhavesh" and candidate says "User's name is Rahul", this is a CONTRADICTION / UPDATE, NOT a NOOP.
- CANONICAL FACTUAL CONTENT: The `updated_content` field MUST be a clean, direct, present-tense declarative statement of the new fact (e.g. "User's name is Rahul."). NEVER write conversational commentary, meta-explanations, or historical correction notes like "User previously told you their name was Bhavesh...".
- COMPATIBLE FACTS: If facts are distinct and compatible (e.g. Python preference and Docker preference), choose "ADD".

OUTPUT FORMAT:
Respond ONLY with a valid JSON object matching:
{
  "action": "NOOP" | "UPDATE" | "ADD",
  "target_id": "uuid-of-existing-memory-or-null",
  "updated_content": "clean-canonical-fact-if-update-or-null",
  "reason": "Brief reason explaining the reconciliation choice."
}
"""


class MemoryReconciler(ABC):
    """Abstract interface for reconciling candidate memories against existing active memories."""

    @abstractmethod
    async def reconcile(
        self,
        candidate: MemoryCandidate,
        existing_memories: List[MemoryRecord],
    ) -> ReconciliationDecision:
        """Decide whether to NOOP, UPDATE, or ADD the candidate memory."""
        pass


class LLMMemoryReconciler(MemoryReconciler):
    """LLM-assisted semantic memory reconciler with strict Pydantic structured output."""

    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str = MEMORY_RECONCILER_SYSTEM_PROMPT,
    ) -> None:
        """Initialize the reconciler with an LLM client."""
        self.llm_client = llm_client
        self.system_prompt = system_prompt

    async def reconcile(
        self,
        candidate: MemoryCandidate,
        existing_memories: List[MemoryRecord],
    ) -> ReconciliationDecision:
        """Evaluate candidate against existing active memories using the LLM."""
        if not existing_memories:
            return ReconciliationDecision(
                action=ReconciliationAction.ADD,
                reason="No existing memories in this category.",
            )

        # Format existing memories for the prompt
        existing_formatted = "\n".join(
            f'- [ID: {m.id}] ({m.memory_type.value}) "{m.content}"'
            for m in existing_memories
        )

        prompt = (
            f"EXISTING ACTIVE MEMORIES IN CATEGORY [{candidate.memory_type.value}]:\n"
            f"{existing_formatted}\n\n"
            f"NEW CANDIDATE MEMORY:\n"
            f'Category: {candidate.memory_type.value}\n'
            f'Content: "{candidate.content}"\n'
            f"Importance: {candidate.importance}\n\n"
            "Decide the reconciliation action (NOOP, UPDATE, or ADD) in strict JSON format."
        )

        try:
            raw_response = await self.llm_client.generate(
                system_prompt=self.system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )

            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)

            data = json.loads(cleaned)
            decision = ReconciliationDecision.model_validate(data)
            logger.debug(
                "Reconciled candidate [%s] -> %s (target_id=%s, reason=%s)",
                candidate.content,
                decision.action.value,
                decision.target_id,
                decision.reason,
            )
            return decision

        except Exception as exc:
            logger.warning(
                "LLM reconciliation failed for candidate '%s': %s. Defaulting to ADD.",
                candidate.content,
                exc,
            )
            return ReconciliationDecision(
                action=ReconciliationAction.ADD,
                reason=f"Reconciliation error fallback ({exc})",
            )
