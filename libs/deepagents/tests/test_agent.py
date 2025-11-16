"""Tests for deep agent creation."""

import pytest

from deepagents import create_deep_agent


def test_create_basic_agent() -> None:
    """Test creating a basic deep agent."""
    agent = create_deep_agent()

    # Should be a compiled graph
    assert hasattr(agent, "invoke")
    assert hasattr(agent, "stream")


def test_create_agent_with_custom_prompt() -> None:
    """Test creating an agent with a custom system prompt."""
    custom_prompt = "You are a helpful assistant."
    agent = create_deep_agent(system_prompt=custom_prompt)

    assert hasattr(agent, "invoke")


def test_create_agent_with_tools() -> None:
    """Test creating an agent with custom tools."""
    from langchain_core.tools import tool

    @tool
    def test_tool(input: str) -> str:
        """A test tool."""
        return f"Result: {input}"

    agent = create_deep_agent(tools=[test_tool])
    assert hasattr(agent, "invoke")


def test_create_agent_with_subagents() -> None:
    """Test creating an agent with subagents."""
    from langchain_core.tools import tool

    @tool
    def specialized_tool(input: str) -> str:
        """A specialized tool."""
        return f"Specialized: {input}"

    subagent = {
        "name": "specialist",
        "description": "A specialized subagent",
        "prompt": "You are a specialist.",
        "tools": [specialized_tool],
    }

    agent = create_deep_agent(subagents=[subagent])
    assert hasattr(agent, "invoke")


def test_agent_without_default_middleware() -> None:
    """Test creating an agent without default middleware."""
    agent = create_deep_agent(include_default_middleware=False)
    assert hasattr(agent, "invoke")
