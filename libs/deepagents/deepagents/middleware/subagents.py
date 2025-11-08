"""SubAgent middleware for spawning specialized subagents."""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool

from deepagents.middleware.base import AgentMiddleware
from deepagents.types import CompiledSubAgent, SubAgent


class SubAgentMiddleware(AgentMiddleware):
    """Middleware that enables spawning of specialized subagents.

    Subagents are useful for:
    - Context isolation: Keep main agent context clean
    - Specialized tasks: Delegate to agents with specific tools/prompts
    - Parallel execution: Multiple subagents can work independently

    The middleware provides a `task` tool that can invoke subagents.
    """

    def __init__(
        self,
        subagents: Sequence[SubAgent | CompiledSubAgent],
        default_model: str | BaseChatModel | None = None,
        default_tools: Sequence[BaseTool] | None = None,
        system_prompt: str = "",
    ) -> None:
        """Initialize the SubAgent middleware.

        Args:
            subagents: List of subagent configurations
            default_model: Default model for subagents (if not specified per-subagent)
            default_tools: Default tools for subagents (if not specified per-subagent)
            system_prompt: Optional custom system prompt override
        """
        self.subagents_config = subagents
        self.default_model = default_model
        self.default_tools = default_tools or []
        self.compiled_subagents: dict[str, Runnable[Any, Any]] = {}

        # Compile or register subagents
        for subagent in subagents:
            if "runnable" in subagent:
                # Pre-compiled subagent
                compiled = subagent  # type: ignore
                self.compiled_subagents[compiled["name"]] = compiled["runnable"]
            else:
                # Will be compiled later when create_agent is available
                # For now, we'll create a placeholder
                pass

        # Create the task tool
        @tool
        def task(
            subagent_name: str, task_description: str, context: str = ""
        ) -> str:
            """Delegate a task to a specialized subagent.

            Use this to:
            - Isolate context for complex subtasks
            - Delegate to specialized agents with specific tools
            - Keep main agent context clean

            Args:
                subagent_name: Name of the subagent to invoke
                task_description: Description of the task to perform
                context: Additional context for the subagent

            Returns:
                Result from the subagent
            """
            if subagent_name not in self.compiled_subagents:
                available = ", ".join(self.compiled_subagents.keys())
                return f"Error: Unknown subagent '{subagent_name}'. Available: {available}"

            # Invoke the subagent
            subagent = self.compiled_subagents[subagent_name]

            # Create input message
            message_content = task_description
            if context:
                message_content = f"Context:\n{context}\n\nTask:\n{task_description}"

            try:
                result = subagent.invoke(
                    {"messages": [HumanMessage(content=message_content)]}
                )

                # Extract the response
                if isinstance(result, dict) and "messages" in result:
                    messages: list[BaseMessage] = result["messages"]
                    # Get the last AI message
                    for msg in reversed(messages):
                        if isinstance(msg, AIMessage):
                            return msg.content if isinstance(msg.content, str) else str(msg.content)  # type: ignore

                return str(result)
            except Exception as e:
                return f"Error invoking subagent: {e}"

        self.tools = [task]

        # Build system prompt with subagent descriptions
        if not system_prompt:
            system_prompt = self._build_system_prompt()

        self.system_prompt = system_prompt
        super().__init__()

    def _build_system_prompt(self) -> str:
        """Build system prompt describing available subagents."""
        prompt_parts = [
            "\n## Subagents\n",
            "You can delegate tasks to specialized subagents using the `task` tool.\n",
            "\n### Available Subagents\n",
        ]

        for subagent in self.subagents_config:
            name = subagent["name"]
            description = subagent["description"]
            prompt_parts.append(f"\n**{name}**:")
            prompt_parts.append(f"  {description}\n")

        prompt_parts.append(
            """
### When to Use Subagents

Use subagents to:
- **Isolate context**: Prevent subtask details from polluting main context
- **Specialize**: Delegate to agents with specific tools/expertise
- **Organize**: Break down complex tasks into manageable pieces

### Best Practices

1. **Provide clear task descriptions** to the subagent
2. **Include relevant context** from your work so far
3. **Wait for subagent completion** before continuing
4. **Extract key insights** from subagent responses for main task
"""
        )

        return "".join(prompt_parts)

    def register_compiled_subagent(
        self, name: str, runnable: Runnable[Any, Any]
    ) -> None:
        """Register a compiled subagent.

        Args:
            name: Name of the subagent
            runnable: Compiled LangGraph graph
        """
        self.compiled_subagents[name] = runnable
