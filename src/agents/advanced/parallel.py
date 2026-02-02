"""Parallel agent execution for concurrent task processing.

This module implements agents that can execute multiple tasks
simultaneously, which is useful for:
- Tasks that can be decomposed into independent subtasks
- Gathering information from multiple sources at once
- Reducing latency when subtasks don't depend on each other
"""

import asyncio
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from agents.base.tools import BASIC_TOOLS
from agents.simple.single_agent import create_single_agent


def extract_text_content(content) -> str:
    """Extract plain text from message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and "text" in block:
                texts.append(block["text"])
        return "\n".join(texts)
    return str(content)


class ParallelState(TypedDict):
    """State for parallel execution."""

    messages: Annotated[list[BaseMessage], add_messages]
    subtasks: list[str]
    subtask_results: dict[str, str]
    final_answer: str


def create_parallel_agent(model, max_parallel: int = 3):
    """Create an agent that can execute subtasks in parallel.

    Args:
        model: A LangChain chat model.
        max_parallel: Maximum number of concurrent subtasks.

    Returns:
        A compiled LangGraph with parallel execution capability.

    Example:
        >>> from langchain_anthropic import ChatAnthropic
        >>> model = ChatAnthropic(model="claude-sonnet-4-20250514")
        >>> agent = create_parallel_agent(model)
        >>> result = agent.invoke({
        ...     "messages": [HumanMessage(content="Compare the weather in NYC, LA, and Chicago")],
        ...     "subtasks": [],
        ...     "subtask_results": {},
        ...     "final_answer": ""
        ... })
    """
    # Create a worker for subtasks
    worker = create_single_agent(model, tools=BASIC_TOOLS)

    decompose_prompt = """You are a task decomposition specialist.

Given a complex task, break it down into independent subtasks that can be
executed in parallel. Each subtask should be:
1. Self-contained (doesn't depend on other subtask results)
2. Specific and actionable
3. Roughly equal in scope

Respond with a JSON array of subtask strings:
["subtask 1 description", "subtask 2 description", ...]

If the task is simple and doesn't need decomposition, respond with:
["original task here"]"""

    synthesize_prompt = """You are a synthesis specialist.

Given the original task and results from parallel subtasks, create a
coherent final answer that:
1. Integrates all relevant information
2. Is well-organized and easy to read
3. Directly addresses the original question

Be concise but comprehensive."""

    def decompose_node(state: ParallelState) -> dict:
        """Break down the task into parallelizable subtasks."""
        messages = state["messages"]
        user_task = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_task = msg.content
                break

        decompose_messages = [
            SystemMessage(content=decompose_prompt),
            HumanMessage(content=f"Decompose this task: {user_task}"),
        ]

        response = model.invoke(decompose_messages)

        # Parse subtasks from response
        import json
        import re

        content = extract_text_content(response.content)
        json_match = re.search(r'\[.*\]', content, re.DOTALL)
        if json_match:
            try:
                subtasks = json.loads(json_match.group())
                if isinstance(subtasks, list):
                    return {"subtasks": subtasks[:max_parallel]}
            except json.JSONDecodeError:
                pass

        # Fallback: use original task
        return {"subtasks": [user_task]}

    def execute_parallel_node(state: ParallelState) -> dict:
        """Execute subtasks (sequentially for simplicity, async version below)."""
        subtasks = state.get("subtasks", [])
        results = {}

        for i, subtask in enumerate(subtasks):
            worker_state = {
                "messages": [HumanMessage(content=subtask)],
                "current_task": subtask,
                "iteration_count": 0,
            }
            result = worker.invoke(worker_state)

            # Extract final answer
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage) and not msg.tool_calls:
                    results[f"subtask_{i}"] = extract_text_content(msg.content)
                    break

        return {"subtask_results": results}

    def synthesize_node(state: ParallelState) -> dict:
        """Combine subtask results into final answer."""
        messages = state["messages"]
        results = state.get("subtask_results", {})

        # Get original task
        user_task = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_task = msg.content
                break

        # Format results
        results_text = "\n\n".join(
            f"**{key}**: {value}" for key, value in results.items()
        )

        synth_messages = [
            SystemMessage(content=synthesize_prompt),
            HumanMessage(
                content=f"Original task: {user_task}\n\nSubtask results:\n{results_text}"
            ),
        ]

        response = model.invoke(synth_messages)

        return {
            "messages": [response],
            "final_answer": extract_text_content(response.content),
        }

    def route_after_decompose(state: ParallelState) -> str:
        """Route based on whether we have subtasks."""
        if state.get("subtasks"):
            return "execute"
        return "synthesize"

    # Build graph
    graph = StateGraph(ParallelState)

    graph.add_node("decompose", decompose_node)
    graph.add_node("execute", execute_parallel_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("decompose")

    graph.add_conditional_edges(
        "decompose",
        route_after_decompose,
        {"execute": "execute", "synthesize": "synthesize"},
    )
    graph.add_edge("execute", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


async def create_async_parallel_agent(model, max_parallel: int = 3):
    """Async version that truly executes in parallel.

    Note: This requires an async-compatible LangChain model.
    Use this when you need actual concurrent execution.
    """
    # This is a simplified example - full implementation would
    # use langgraph's async features and asyncio.gather()
    pass
