"""Base middleware class for deep agents."""

from abc import ABC
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool


class AgentMiddleware(ABC):
    """Base class for agent middleware.

    Middleware can provide:
    - Additional tools for the agent
    - System prompt additions
    - State schema extensions

    Subclasses should override the attributes they want to provide.
    """

    # Tools that this middleware provides
    tools: Sequence[BaseTool] = []

    # System prompt addition (will be appended to main system prompt)
    system_prompt: str = ""

    # Custom tool descriptions (optional overrides)
    custom_tool_descriptions: dict[str, str] = {}

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the middleware.

        Args:
            **kwargs: Additional configuration options
        """
        # Allow subclasses to accept configuration
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
