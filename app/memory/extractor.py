"""Memory extraction abstraction and LLM implementation enforcing atomic facts and canonical phrasing."""

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import List

from app.agent.llm import LLMClient
from app.memory.models import MemoryCandidate, MemoryExtractionResult, MemoryType

logger = logging.getLogger(__name__)

MEMORY_EXTRACTOR_SYSTEM_PROMPT = """You are an intelligent memory extraction system for an AI Agent.
Your job is to analyze the conversation exchange between a User and the Assistant, and extract durable facts worth permanently remembering about the user.

CATEGORIES (Use exact name):
- USER_PROFILE: User identity, name, role, background, location.
- PREFERENCE: Explicit preferences regarding tools, languages, workflows.
- GOAL: Objectives, targets, learning ambitions.
- PROJECT: Projects, repositories, software being built.
- FACT: Durable environment or system facts stated by the user.

CORE EXTRACTION RULES:
1. ATOMIC EXTRACTION:
   - Extract discrete, single-fact memories.
   - If a sentence contains multiple distinct facts (e.g. learning a topic AND building a project), you MUST split them into SEPARATE memory candidate objects.
   - Example Input: "I am learning Agentic AI and building mini-ask-agentic-ai."
   - Example Output:
     Memory 1 (GOAL): "User is learning Agentic AI."
     Memory 2 (PROJECT): "User is building 'mini-ask-agentic-ai'."

2. CANONICAL SUBJECT & PHRASING:
   - ALWAYS standardize the subject to "User" or "User's" in the 3rd person (e.g., "User prefers Python.", "User's name is Bhavesh.", "User is located in Pune.").
   - NEVER use first-person pronouns ("I", "my", "we") or raw names as the primary subject.
   - Write clear, concise, declarative factual statements in present tense.

3. DURABLE KNOWLEDGE ONLY:
   - DO NOT extract transient greetings ("Hello", "Thanks", "Goodbye").
   - DO NOT extract general knowledge Q&A (e.g., "What is Python?", "Explain algorithms").
   - DO NOT extract temporary debugging steps or momentary conversational filler.
   - DO NOT extract sensitive credentials, passwords, tokens, or API keys.

4. OUTPUT FORMAT:
   - Respond ONLY with valid JSON conforming to:
{
  "memories": [
    {
      "content": "Canonical factual statement (e.g. User is learning Agentic AI.)",
      "memory_type": "GOAL",
      "importance": 4,
      "confidence": 1.0
    }
  ]
}
5. If no durable facts are present in the exchange, output: {"memories": []}
6. Do NOT include markdown commentary or introductory text.
"""


class MemoryExtractor(ABC):
    """Abstract interface for extracting candidate long-term memories from conversation turns."""

    @abstractmethod
    async def extract_memories(
        self,
        user_message: str,
        assistant_response: str,
    ) -> List[MemoryCandidate]:
        """Analyze a conversation turn and return a list of extracted MemoryCandidate objects."""
        pass


class LLMMemoryExtractor(MemoryExtractor):
    """LLM-powered memory extractor using structured JSON generation."""

    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str = MEMORY_EXTRACTOR_SYSTEM_PROMPT,
    ) -> None:
        """Initialize the extractor with an LLMClient."""
        self.llm_client = llm_client
        self.system_prompt = system_prompt

    async def extract_memories(
        self,
        user_message: str,
        assistant_response: str,
    ) -> List[MemoryCandidate]:
        """Extract candidate memories from the user message and assistant response."""
        prompt = (
            f"User Message:\n{user_message.strip()}\n\n"
            f"Assistant Response:\n{assistant_response.strip()}\n\n"
            "Extract any durable long-term memories in the required atomic JSON format."
        )

        try:
            raw_response = await self.llm_client.generate(
                system_prompt=self.system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )

            # Strip markdown code fencing if present (e.g., ```json ... ```)
            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)

            data = json.loads(cleaned)
            result = MemoryExtractionResult.model_validate(data)
            logger.debug(
                "Extracted %d atomic candidate memories from conversation turn",
                len(result.memories),
            )
            return result.memories

        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse memory extraction JSON response: %s", exc)
            return []
        except Exception as exc:
            logger.warning("Memory extraction failed: %s", exc)
            return []
