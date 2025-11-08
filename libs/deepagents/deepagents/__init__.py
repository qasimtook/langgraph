"""Deep Agents: Advanced agent patterns with planning, filesystem, and subagent capabilities."""

from deepagents.core import create_deep_agent
from deepagents.middleware.base import AgentMiddleware
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from deepagents.middleware.todolist import TodoListMiddleware
from deepagents.types import CompiledSubAgent, SubAgent

__all__ = [
    "create_deep_agent",
    "AgentMiddleware",
    "TodoListMiddleware",
    "FilesystemMiddleware",
    "SubAgentMiddleware",
    "SubAgent",
    "CompiledSubAgent",
]

__version__ = "0.1.0"
