"""Tests for middleware components."""

import pytest

from deepagents.middleware.base import AgentMiddleware
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.todolist import TodoListMiddleware


def test_base_middleware() -> None:
    """Test base middleware initialization."""
    middleware = AgentMiddleware()
    assert middleware.tools == []
    assert middleware.system_prompt == ""
    assert middleware.custom_tool_descriptions == {}


def test_todolist_middleware() -> None:
    """Test TodoList middleware."""
    middleware = TodoListMiddleware()

    # Should have write_todos tool
    assert len(middleware.tools) == 1
    assert middleware.tools[0].name == "write_todos"

    # Should have system prompt
    assert "write_todos" in middleware.system_prompt
    assert "Task Management" in middleware.system_prompt


def test_filesystem_middleware() -> None:
    """Test Filesystem middleware."""
    middleware = FilesystemMiddleware()

    # Should have 6 tools
    assert len(middleware.tools) == 6

    tool_names = {tool.name for tool in middleware.tools}
    expected_tools = {"ls", "read_file", "write_file", "edit_file", "glob", "grep"}
    assert tool_names == expected_tools

    # Should have system prompt
    assert "Filesystem Tools" in middleware.system_prompt


def test_filesystem_backend() -> None:
    """Test filesystem backend operations."""
    from deepagents.middleware.filesystem import FilesystemBackend

    backend = FilesystemBackend()

    # Test write and read
    backend.write_file("test.txt", "Hello, World!")
    assert backend.exists("test.txt")
    assert backend.read_file("test.txt") == "Hello, World!"

    # Test edit
    backend.edit_file("test.txt", "World", "Python")
    assert backend.read_file("test.txt") == "Hello, Python!"

    # Test list files
    backend.write_file("test2.txt", "Another file")
    files = backend.list_files(".")
    assert "test.txt" in files or "test2.txt" in files

    # Test glob
    backend.write_file("data.json", '{"key": "value"}')
    json_files = backend.glob_files("*.json")
    assert "data.json" in json_files


def test_custom_middleware() -> None:
    """Test creating custom middleware."""
    from langchain_core.tools import tool

    @tool
    def custom_tool(input: str) -> str:
        """A custom tool."""
        return f"Processed: {input}"

    class CustomMiddleware(AgentMiddleware):
        tools = [custom_tool]
        system_prompt = "This is a custom middleware"

    middleware = CustomMiddleware()
    assert len(middleware.tools) == 1
    assert middleware.tools[0].name == "custom_tool"
    assert middleware.system_prompt == "This is a custom middleware"
