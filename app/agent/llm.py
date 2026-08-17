"""LLM abstraction and concrete Ollama implementation."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import httpx

logger = logging.getLogger(__name__)


# ============================================================================
# Domain Exceptions
# ============================================================================


class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMConnectionError(LLMError):
    """Raised when communication with the LLM service fails due to network/connectivity issues."""


class LLMModelNotFoundError(LLMError):
    """Raised when the requested model is not available or not found in the LLM provider."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM request exceeds the configured timeout."""


class LLMResponseError(LLMError):
    """Raised when the LLM provider returns an unexpected status code or malformed payload."""


# ============================================================================
# LLM Interface Abstraction
# ============================================================================


class LLMClient(ABC):
    """Abstract interface for LLM communication.
    
    The Agent depends solely on this abstraction rather than any concrete provider
    (e.g., Ollama, Azure OpenAI, Anthropic). This ensures provider interchangeability
    without touching agent orchestration logic.
    """

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> str:
        """Generate a text completion given a system prompt and conversation messages.

        Args:
            system_prompt: High-level instructions defining agent persona and behavioral constraints.
            messages: List of message dictionaries with 'role' ('user'/'assistant') and 'content'.

        Returns:
            The generated response string.

        Raises:
            LLMConnectionError: If LLM service cannot be reached.
            LLMModelNotFoundError: If the configured model does not exist.
            LLMTimeoutError: If the request times out.
            LLMResponseError: If the response is invalid or an unexpected HTTP error occurs.
        """
        pass


# ============================================================================
# Concrete Ollama Implementation
# ============================================================================


class OllamaLLMClient(LLMClient):
    """Concrete LLM client communicating with a real local Ollama instance via HTTP."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        """Initialize the Ollama client.

        Args:
            base_url: Base URL of the Ollama server (e.g., http://localhost:11434).
            model: Name of the local model to invoke (e.g., llama3.1:8b, mistral, phi3).
            timeout: Maximum wait time in seconds for the generation request.
            http_client: Optional shared httpx.AsyncClient instance for connection pooling.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._external_client = http_client

    async def _get_client(self) -> httpx.AsyncClient:
        """Return the shared HTTP client or create a transient one."""
        if self._external_client is not None and not self._external_client.is_closed:
            return self._external_client
        return httpx.AsyncClient(timeout=self.timeout)

    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> str:
        """Generate a response using Ollama's local chat API endpoint (/api/chat)."""
        endpoint = f"{self.base_url}/api/chat"

        # Build message history prefixed with system prompt
        formatted_messages = [{"role": "system", "content": system_prompt}] + messages

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": False,
        }

        should_close_client = self._external_client is None
        client = await self._get_client()

        try:
            logger.debug(
                "Sending request to Ollama endpoint: %s with model: %s",
                endpoint,
                self.model,
            )

            response = await client.post(endpoint, json=payload)
            response.raise_for_status()

            data = response.json()

            # Optional: Log Ollama performance metadata if present
            if "total_duration" in data or "eval_count" in data:
                logger.debug(
                    "Ollama metadata - eval_count: %s, total_duration_ns: %s",
                    data.get("eval_count"),
                    data.get("total_duration"),
                )

            message_data = data.get("message")
            if not message_data or "content" not in message_data:
                raise LLMResponseError(
                    f"Malformed response from Ollama: missing 'message.content'. Response: {data}"
                )

            return str(message_data["content"])

        except httpx.ConnectError as exc:
            logger.error("Failed to connect to Ollama at %s: %s", self.base_url, exc)
            raise LLMConnectionError(
                f"Cannot connect to Ollama server at '{self.base_url}'. "
                "Please verify that the Ollama daemon is running."
            ) from exc

        except httpx.TimeoutException as exc:
            logger.error("Timeout communicating with Ollama at %s after %ss: %s", self.base_url, self.timeout, exc)
            raise LLMTimeoutError(
                f"Request to Ollama timed out after {self.timeout} seconds."
            ) from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            error_body = exc.response.text
            logger.error("Ollama returned HTTP error status %s: %s", status_code, error_body)

            if status_code == 404:
                raise LLMModelNotFoundError(
                    f"Model '{self.model}' not found in Ollama. "
                    f"Please pull the model using: 'ollama pull {self.model}'."
                ) from exc

            raise LLMResponseError(
                f"Ollama server returned HTTP {status_code}: {error_body}"
            ) from exc

        except (KeyError, ValueError) as exc:
            logger.error("Failed to parse Ollama JSON response: %s", exc)
            raise LLMResponseError(f"Invalid JSON response from Ollama: {exc}") from exc

        finally:
            if should_close_client and not client.is_closed:
                await client.aclose()
