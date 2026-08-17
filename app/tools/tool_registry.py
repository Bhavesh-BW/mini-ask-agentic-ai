"""Tool registry architectural abstraction.

IMPORTANT ARCHITECTURAL NOTE:
This component is an architectural placeholder for Phase 1.
Tool definition, registration, selection, and execution will be implemented
in Phase 6 (Tools), Phase 7 (Tool Selection and Execution), and Phase 8 (MCP Integration).
It contains NO fake implementations in Phase 1.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional


class ToolRegistry(ABC):
    """Abstract interface for managing and discovering agent-executable tools.
    
    In Phase 6 and Phase 7, this registry will register domain tools (e.g. calculator,
    search, zone details) and format their JSON schemas for LLM tool-calling.
    In Phase 8, it will connect to external Model Context Protocol (MCP) servers.
    """

    @abstractmethod
    def register(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
        parameters_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register a new tool into the registry.

        Args:
            name: Unique name of the tool.
            description: Description of what the tool does (used by LLM for tool selection).
            func: Callable function implementing the tool logic.
            parameters_schema: Optional JSON Schema describing function arguments.

        Raises:
            NotImplementedError: Tool registry is scheduled for Phase 6.
        """
        raise NotImplementedError("ToolRegistry.register will be implemented in Phase 6.")

    @abstractmethod
    def get_tool(self, name: str) -> Optional[Callable[..., Any]]:
        """Retrieve a tool callable by its unique name.

        Args:
            name: The tool name.

        Raises:
            NotImplementedError: Tool registry is scheduled for Phase 6.
        """
        raise NotImplementedError("ToolRegistry.get_tool will be implemented in Phase 6.")

    @abstractmethod
    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tool schemas for LLM prompt or function calling.

        Raises:
            NotImplementedError: Tool registry is scheduled for Phase 6.
        """
        raise NotImplementedError("ToolRegistry.list_tools will be implemented in Phase 6.")
