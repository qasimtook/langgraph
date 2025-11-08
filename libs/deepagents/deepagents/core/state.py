"""State definitions for deep agents."""

from collections.abc import Sequence
from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class DeepAgentState(TypedDict):
    """State for a deep agent.

    Attributes:
        messages: The conversation history
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
