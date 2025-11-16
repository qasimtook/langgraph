"""TodoList middleware for planning and task tracking."""

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from deepagents.middleware.base import AgentMiddleware


class TodoItem(BaseModel):
    """A single todo item."""

    content: str = Field(description="The imperative form describing what needs to be done")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="Current status of the task"
    )
    activeForm: str = Field(
        description="The present continuous form shown during execution"
    )


class TodoListMiddleware(AgentMiddleware):
    """Middleware that provides todo list planning capabilities.

    This middleware adds a `write_todos` tool that allows agents to:
    - Break down complex tasks into discrete steps
    - Track progress across multiple tasks
    - Adapt plans as new information emerges

    The agent should mark exactly ONE task as in_progress at any time,
    and update tasks to completed immediately after finishing them.
    """

    def __init__(self, system_prompt: str = "") -> None:
        """Initialize the TodoList middleware.

        Args:
            system_prompt: Optional custom system prompt override
        """
        # Create the write_todos tool
        @tool
        def write_todos(todos: list[TodoItem]) -> str:
            """Update the todo list to track task progress.

            Use this tool to:
            - Plan complex multi-step tasks
            - Track progress on tasks
            - Mark tasks as completed when done
            - Add new tasks discovered during implementation

            Important rules:
            - Exactly ONE task should be in_progress at a time
            - Mark tasks as completed IMMEDIATELY after finishing
            - Use imperative form for content: "Fix bug", "Run tests"
            - Use present continuous for activeForm: "Fixing bug", "Running tests"

            Args:
                todos: List of todo items with status tracking
            """
            # In a real implementation, this would update agent state
            # For now, it just returns a confirmation
            status_counts = {"pending": 0, "in_progress": 0, "completed": 0}
            for todo in todos:
                status_counts[todo.status] += 1

            return (
                f"Updated todo list: {len(todos)} total tasks "
                f"({status_counts['completed']} completed, "
                f"{status_counts['in_progress']} in progress, "
                f"{status_counts['pending']} pending)"
            )

        self.tools = [write_todos]

        # Set default system prompt if not provided
        if not system_prompt:
            system_prompt = """
## Task Management

You have access to the `write_todos` tool to help you manage and plan tasks.

### When to Use the Todo List

Use `write_todos` proactively in these scenarios:
1. **Complex multi-step tasks** - When a task requires 3+ distinct steps
2. **Non-trivial and complex tasks** - Tasks requiring careful planning
3. **User provides multiple tasks** - Lists of things to be done
4. **After receiving new instructions** - Immediately capture requirements
5. **When starting work** - Mark tasks as in_progress BEFORE beginning
6. **After completing a task** - Mark as completed IMMEDIATELY

### When NOT to Use

Skip the todo list when:
1. Single, straightforward task
2. Trivial task with no organizational benefit
3. Task can be completed in <3 trivial steps
4. Purely conversational/informational request

### Task Management Rules

1. **Task States**:
   - `pending`: Not yet started
   - `in_progress`: Currently working (EXACTLY ONE at a time)
   - `completed`: Finished successfully

2. **Task Descriptions**:
   - `content`: Imperative form (e.g., "Run tests", "Fix bug")
   - `activeForm`: Present continuous (e.g., "Running tests", "Fixing bug")

3. **Completion Requirements**:
   - ONLY mark completed when FULLY accomplished
   - If errors/blockers occur, keep as in_progress
   - Create new task for blockers instead
   - Never mark completed if:
     * Tests are failing
     * Implementation is partial
     * Unresolved errors exist
     * Missing files/dependencies

4. **Best Practices**:
   - Update task status in real-time
   - Mark complete IMMEDIATELY after finishing (don't batch)
   - Exactly ONE task in_progress at any time
   - Complete current tasks before starting new ones
   - Remove irrelevant tasks entirely
"""

        self.system_prompt = system_prompt
        super().__init__()
