"""Filesystem middleware for context management and memory."""

import os
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import tool

from deepagents.middleware.base import AgentMiddleware


class FilesystemBackend:
    """Backend for storing and retrieving files.

    By default, uses an in-memory dictionary. Can be extended
    to use actual filesystem, database, or other storage.
    """

    def __init__(self, base_path: str | None = None) -> None:
        """Initialize the filesystem backend.

        Args:
            base_path: Optional base path for file storage (in-memory if None)
        """
        self.base_path = base_path
        self.memory_files: dict[str, str] = {}

    def exists(self, filepath: str) -> bool:
        """Check if a file exists."""
        if self.base_path:
            return os.path.exists(os.path.join(self.base_path, filepath))
        return filepath in self.memory_files

    def list_files(self, directory: str = ".") -> list[str]:
        """List files in a directory."""
        if self.base_path:
            dir_path = os.path.join(self.base_path, directory)
            if os.path.exists(dir_path):
                return os.listdir(dir_path)
            return []
        # In memory: list files in directory
        prefix = directory.rstrip("/") + "/" if directory != "." else ""
        files = []
        for path in self.memory_files.keys():
            if path.startswith(prefix):
                rel_path = path[len(prefix) :]
                if "/" not in rel_path:  # Only immediate children
                    files.append(rel_path)
        return files

    def read_file(
        self, filepath: str, start_line: int = 1, num_lines: int | None = None
    ) -> str:
        """Read a file or portion of it."""
        if self.base_path:
            full_path = os.path.join(self.base_path, filepath)
            if not os.path.exists(full_path):
                raise FileNotFoundError(f"File not found: {filepath}")
            with open(full_path, "r") as f:
                lines = f.readlines()
        else:
            if filepath not in self.memory_files:
                raise FileNotFoundError(f"File not found: {filepath}")
            lines = self.memory_files[filepath].split("\n")

        # Apply line filtering
        start_idx = max(0, start_line - 1)
        if num_lines is not None:
            end_idx = start_idx + num_lines
            lines = lines[start_idx:end_idx]
        else:
            lines = lines[start_idx:]

        return "\n".join(lines)

    def write_file(self, filepath: str, content: str) -> None:
        """Write content to a file."""
        if self.base_path:
            full_path = os.path.join(self.base_path, filepath)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w") as f:
                f.write(content)
        else:
            self.memory_files[filepath] = content

    def edit_file(self, filepath: str, old_text: str, new_text: str) -> None:
        """Edit a file by replacing old_text with new_text."""
        content = self.read_file(filepath)
        if old_text not in content:
            raise ValueError(f"Text not found in file: {old_text[:50]}...")
        new_content = content.replace(old_text, new_text, 1)
        self.write_file(filepath, new_content)

    def glob_files(self, pattern: str) -> list[str]:
        """Find files matching a glob pattern."""
        if self.base_path:
            base = Path(self.base_path)
            return [str(p.relative_to(base)) for p in base.glob(pattern)]
        # In memory: simple pattern matching
        import fnmatch

        return [f for f in self.memory_files.keys() if fnmatch.fnmatch(f, pattern)]

    def grep_files(
        self, pattern: str, filepath: str | None = None, regex: bool = False
    ) -> dict[str, list[tuple[int, str]]]:
        """Search for pattern in files.

        Args:
            pattern: Search pattern
            filepath: Optional specific file to search (searches all if None)
            regex: Whether to treat pattern as regex

        Returns:
            Dict mapping filepath to list of (line_number, line_content) tuples
        """
        results: dict[str, list[tuple[int, str]]] = {}

        files_to_search = [filepath] if filepath else list(self.memory_files.keys())

        for fp in files_to_search:
            try:
                content = self.read_file(fp)
                lines = content.split("\n")
                matches = []

                for i, line in enumerate(lines, 1):
                    if regex:
                        if re.search(pattern, line):
                            matches.append((i, line))
                    else:
                        if pattern in line:
                            matches.append((i, line))

                if matches:
                    results[fp] = matches
            except FileNotFoundError:
                continue

        return results


class FilesystemMiddleware(AgentMiddleware):
    """Middleware that provides filesystem tools for context management.

    Provides tools for:
    - ls: List files in a directory
    - read_file: Read file contents
    - write_file: Write new files
    - edit_file: Edit existing files
    - glob: Find files matching patterns
    - grep: Search for content in files

    These tools allow agents to offload large context to storage,
    preventing context window overflow.
    """

    def __init__(
        self,
        backend: FilesystemBackend | None = None,
        system_prompt: str = "",
        custom_tool_descriptions: dict[str, str] | None = None,
    ) -> None:
        """Initialize the Filesystem middleware.

        Args:
            backend: Optional custom filesystem backend
            system_prompt: Optional custom system prompt override
            custom_tool_descriptions: Optional custom tool descriptions
        """
        self.backend = backend or FilesystemBackend()

        # Create filesystem tools
        @tool
        def ls(directory: str = ".") -> str:
            """List files and directories.

            Args:
                directory: Directory to list (defaults to current directory)

            Returns:
                List of files and directories
            """
            files = self.backend.list_files(directory)
            if not files:
                return f"No files found in {directory}"
            return "\n".join(files)

        @tool
        def read_file(
            filepath: str, start_line: int = 1, num_lines: int | None = None
        ) -> str:
            """Read a file or portion of it.

            Args:
                filepath: Path to the file
                start_line: Line number to start reading from (1-indexed)
                num_lines: Number of lines to read (reads all if None)

            Returns:
                File contents
            """
            try:
                return self.backend.read_file(filepath, start_line, num_lines)
            except FileNotFoundError as e:
                return f"Error: {e}"

        @tool
        def write_file(filepath: str, content: str) -> str:
            """Write content to a new file.

            Use this to save information, research results, or other
            data that would take up too much context.

            Args:
                filepath: Path where file should be written
                content: Content to write to the file

            Returns:
                Confirmation message
            """
            self.backend.write_file(filepath, content)
            return f"Successfully wrote to {filepath}"

        @tool
        def edit_file(filepath: str, old_text: str, new_text: str) -> str:
            """Edit an existing file by replacing text.

            Args:
                filepath: Path to the file to edit
                old_text: Text to find and replace
                new_text: Text to replace with

            Returns:
                Confirmation message
            """
            try:
                self.backend.edit_file(filepath, old_text, new_text)
                return f"Successfully edited {filepath}"
            except (FileNotFoundError, ValueError) as e:
                return f"Error: {e}"

        @tool
        def glob(pattern: str) -> str:
            """Find files matching a pattern.

            Args:
                pattern: Glob pattern (e.g., "*.txt", "**/*.py")

            Returns:
                List of matching files
            """
            files = self.backend.glob_files(pattern)
            if not files:
                return f"No files found matching pattern: {pattern}"
            return "\n".join(files)

        @tool
        def grep(
            pattern: str,
            filepath: str | None = None,
            mode: Literal["literal", "regex"] = "literal",
        ) -> str:
            """Search for pattern in files.

            Args:
                pattern: Search pattern
                filepath: Optional specific file to search (searches all if None)
                mode: Search mode ('literal' or 'regex')

            Returns:
                Search results with line numbers
            """
            results = self.backend.grep_files(
                pattern, filepath, regex=(mode == "regex")
            )

            if not results:
                return f"No matches found for pattern: {pattern}"

            output = []
            for fp, matches in results.items():
                output.append(f"\n{fp}:")
                for line_num, line_content in matches:
                    output.append(f"  {line_num}: {line_content}")

            return "\n".join(output)

        self.tools = [ls, read_file, write_file, edit_file, glob, grep]

        # Set default system prompt if not provided
        if not system_prompt:
            system_prompt = """
## Filesystem Tools

You have access to filesystem tools for managing context and memory.

### Available Tools

1. **ls**: List files in a directory
2. **read_file**: Read file contents (supports line ranges)
3. **write_file**: Create new files to store information
4. **edit_file**: Edit existing files by replacing text
5. **glob**: Find files matching patterns (e.g., "*.txt", "**/*.py")
6. **grep**: Search for content in files (literal or regex)

### When to Use Filesystem

Use filesystem tools to:
- **Offload large context**: Save search results, research data, or tool outputs
- **Manage variable-length results**: Store web search results, API responses
- **Build long-term memory**: Save information across conversation turns
- **Organize complex tasks**: Keep track of multi-step processes

### Best Practices

1. **Write important information immediately** to avoid context overflow
2. **Use descriptive filenames** (e.g., "research_results.txt", "api_data.json")
3. **Read files in chunks** for large files using start_line and num_lines
4. **Use glob** to find files when you don't know exact paths
5. **Use grep** to search across multiple files efficiently
"""

        self.system_prompt = system_prompt
        self.custom_tool_descriptions = custom_tool_descriptions or {}
        super().__init__()
