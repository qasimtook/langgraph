"""Type definitions for deep agents."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from typing_extensions import NotRequired, TypedDict


class InterruptOnConfig(TypedDict):
    """Configuration for tool interrupts."""

    allowed_decisions: list[str]


class SubAgent(TypedDict):
    """Configuration for a subagent.

    Attributes:
        name: The name of the subagent
        description: Description shown to the main agent
        prompt: System prompt for the subagent
        tools: Tools available to the subagent
        model: Optional model name or instance for the subagent
        middleware: Optional additional middleware for the subagent
        interrupt_on: Optional interrupt configuration for tools
    """

    name: str
    description: str
    prompt: str
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]]
    model: NotRequired[str | BaseChatModel]
    middleware: NotRequired[list[Any]]  # AgentMiddleware, avoiding circular import
    interrupt_on: NotRequired[dict[str, bool | InterruptOnConfig]]


class CompiledSubAgent(TypedDict):
    """A pre-compiled subagent.

    Attributes:
        name: The name of the subagent
        description: Description shown to the main agent
        runnable: The pre-built LangGraph graph
    """

    name: str
    description: str
    runnable: Runnable[Any, Any]
