"""Example research agent using deep agents."""

import os
from typing import Literal

from deepagents import create_deep_agent

# Check if tavily is available
try:
    from tavily import TavilyClient

    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print(
        "Warning: tavily-python not installed. Install with `pip install tavily-python`"
    )


def create_research_agent() -> None:
    """Create and demonstrate a research agent."""
    if not TAVILY_AVAILABLE:
        print("Tavily is required for this example. Install with: pip install tavily-python")
        return

    # Initialize Tavily client
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        print("Error: TAVILY_API_KEY environment variable not set")
        print("Get your API key at: https://www.tavily.com/")
        return

    tavily_client = TavilyClient(api_key=api_key)

    # Define the web search tool
    def internet_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ) -> dict:
        """Run a web search using Tavily.

        Args:
            query: The search query
            max_results: Maximum number of results to return
            topic: Topic category for the search
            include_raw_content: Whether to include raw page content

        Returns:
            Search results from Tavily
        """
        return tavily_client.search(  # type: ignore
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

    # System prompt for the research agent
    research_instructions = """You are an expert researcher. Your job is to conduct thorough research and write polished reports.

You have access to an internet search tool as your primary means of gathering information.

## Research Process

1. **Plan your research**: Use the write_todos tool to break down the research into steps
2. **Conduct searches**: Use internet_search to gather information on each topic
3. **Save findings**: Use write_file to save important findings to avoid context overflow
4. **Synthesize**: Read your saved files and synthesize a comprehensive report
5. **Finalize**: Write the final report to a file

## internet_search Tool

Use this to run web searches. You can:
- Specify the number of results (max_results)
- Choose the topic category (general, news, finance)
- Include raw content for deeper analysis

## Best Practices

- Save search results to files immediately to manage context
- Use descriptive filenames like "search_results_topic.txt"
- Break down complex topics into multiple focused searches
- Cite sources in your final report
"""

    # Create the deep agent
    agent = create_deep_agent(
        model="anthropic:claude-sonnet-4-5-20250929",
        tools=[internet_search],
        system_prompt=research_instructions,
    )

    print("Research Agent Created!")
    print("=" * 50)
    print()

    # Example query
    query = "What is LangGraph and how is it used in AI agent development?"

    print(f"Query: {query}")
    print("=" * 50)
    print()

    # Invoke the agent
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})

    # Print the result
    print("Agent Response:")
    print("=" * 50)
    for message in result["messages"]:
        if hasattr(message, "content"):
            print(f"\n{message.type}: {message.content}")
            print()


if __name__ == "__main__":
    create_research_agent()
