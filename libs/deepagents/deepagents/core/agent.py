"""Core deep agent creation."""

from collections.abc import Callable, Sequence
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.types import Checkpointer

from deepagents.core.state import DeepAgentState
from deepagents.middleware.base import AgentMiddleware
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from deepagents.middleware.todolist import TodoListMiddleware
from deepagents.types import CompiledSubAgent, InterruptOnConfig, SubAgent


def _init_model(model: str | BaseChatModel) -> BaseChatModel:
    """Initialize a chat model from string or instance."""
    if isinstance(model, str):
        try:
            from langchain.chat_models import init_chat_model  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError(
                "Please install langchain (`pip install langchain`) to "
                "use '<provider>:<model>' string syntax for `model` parameter."
            )
        return cast(BaseChatModel, init_chat_model(model))
    return model


def _compile_subagent(
    subagent: SubAgent,
    default_model: str | BaseChatModel | None,
    default_tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]],
) -> CompiledStateGraph:
    """Compile a subagent configuration into a runnable graph.

    Args:
        subagent: Subagent configuration
        default_model: Default model if not specified
        default_tools: Default tools if not specified

    Returns:
        Compiled subagent graph
    """
    model = subagent.get("model", default_model)
    if model is None:
        raise ValueError(
            f"No model specified for subagent '{subagent['name']}' and no default_model provided"
        )

    tools = list(subagent.get("tools", default_tools))
    middleware = subagent.get("middleware", [])
    interrupt_on = subagent.get("interrupt_on", {})

    # Recursively call create_deep_agent for the subagent
    # but without the default middleware to avoid infinite loops
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=subagent["prompt"],
        middleware=middleware,
        interrupt_on=interrupt_on,
        include_default_middleware=False,  # Don't add default middleware to subagents
    )


def create_deep_agent(
    model: str | BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
    *,
    system_prompt: str = "",
    middleware: Sequence[AgentMiddleware] | None = None,
    subagents: Sequence[SubAgent | CompiledSubAgent] | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    checkpointer: Checkpointer | None = None,
    include_default_middleware: bool = True,
) -> CompiledStateGraph:
    """Create a deep agent with planning, filesystem, and subagent capabilities.

    Args:
        model: Language model to use. Can be a model instance or string like "openai:gpt-4".
               Defaults to "anthropic:claude-sonnet-4-5-20250929".
        tools: Additional tools for the agent to use
        system_prompt: System prompt for the agent
        middleware: Additional middleware to apply
        subagents: Subagent configurations
        interrupt_on: Tool interrupt configuration for human-in-the-loop
        checkpointer: Checkpoint saver for persistence
        include_default_middleware: Whether to include default middleware (TodoList, Filesystem, SubAgent)

    Returns:
        Compiled LangGraph state graph

    Example:
        ```python
        from deepagents import create_deep_agent

        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5-20250929",
            tools=[my_tool],
            system_prompt="You are a helpful assistant.",
        )

        result = agent.invoke({"messages": [{"role": "user", "content": "Hello"}]})
        ```
    """
    # Set default model
    if model is None:
        model = "anthropic:claude-sonnet-4-5-20250929"

    chat_model = _init_model(model)

    # Initialize middleware list
    all_middleware: list[AgentMiddleware] = []

    # Add default middleware if requested
    if include_default_middleware:
        all_middleware.extend(
            [
                TodoListMiddleware(),
                FilesystemMiddleware(),
            ]
        )

    # Process subagents
    if subagents:
        # Create SubAgentMiddleware
        subagent_middleware = SubAgentMiddleware(
            subagents=subagents, default_model=model, default_tools=tools or []
        )

        # Compile SubAgent configurations
        for subagent in subagents:
            if "runnable" not in subagent:
                # Need to compile this subagent
                compiled = _compile_subagent(
                    cast(SubAgent, subagent), model, tools or []
                )
                subagent_middleware.register_compiled_subagent(
                    subagent["name"], compiled
                )

        all_middleware.append(subagent_middleware)

    # Add custom middleware
    if middleware:
        all_middleware.extend(middleware)

    # Collect tools and system prompts from middleware
    all_tools: list[BaseTool | Callable[..., Any] | dict[str, Any]] = list(tools or [])
    system_prompt_parts = []

    # Build comprehensive system prompt
    default_system_prompt = """You are a helpful AI assistant with advanced capabilities.

You have access to tools that enable you to:
- Plan and track complex multi-step tasks
- Store and retrieve information using a filesystem
- Delegate to specialized subagents

Use these capabilities wisely to solve complex problems effectively."""

    if system_prompt:
        system_prompt_parts.append(system_prompt)
    else:
        system_prompt_parts.append(default_system_prompt)

    # Add middleware tools and prompts
    for mw in all_middleware:
        if mw.tools:
            all_tools.extend(mw.tools)
        if mw.system_prompt:
            system_prompt_parts.append(mw.system_prompt)

    # Combine system prompts
    combined_system_prompt = "\n\n".join(system_prompt_parts)

    # Create tool node
    tool_node = ToolNode(all_tools)

    # Bind tools to model
    if all_tools:
        chat_model = chat_model.bind_tools(all_tools)

    # Create the agent function
    def call_model(state: DeepAgentState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        """Call the language model with the current state."""
        messages = list(state["messages"])

        # Prepend system message
        messages_with_system = [SystemMessage(content=combined_system_prompt)] + messages

        response = chat_model.invoke(messages_with_system, config)
        return {"messages": [cast(AIMessage, response)]}

    async def acall_model(
        state: DeepAgentState, config: RunnableConfig
    ) -> dict[str, list[BaseMessage]]:
        """Async version of call_model."""
        messages = list(state["messages"])

        # Prepend system message
        messages_with_system = [SystemMessage(content=combined_system_prompt)] + messages

        response = await chat_model.ainvoke(messages_with_system, config)
        return {"messages": [cast(AIMessage, response)]}

    # Define routing function
    def should_continue(state: DeepAgentState) -> str:
        """Determine whether to continue or end."""
        messages = state["messages"]
        last_message = messages[-1]

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    # Build the graph
    workflow = StateGraph(DeepAgentState)

    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)

    # Add edges
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, ["tools", END])
    workflow.add_edge("tools", "agent")

    # Compile the graph
    return workflow.compile(checkpointer=checkpointer)
