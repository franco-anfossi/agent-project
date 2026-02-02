"""Agent state schemas for LangGraph.

State is the central data structure that flows through the graph.
It contains the conversation history, intermediate results, and any
data needed by the agent to make decisions.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Base state for a single agent.

    Attributes:
        messages: The conversation history. Uses add_messages reducer
            to automatically append new messages.
        current_task: Description of what the agent is trying to accomplish.
        iteration_count: Number of reasoning loops completed.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    current_task: str
    iteration_count: int


class MultiAgentState(AgentState):
    """State for multi-agent systems with handoffs.

    Extends AgentState with fields for tracking which agent is active
    and the history of agent handoffs.

    Attributes:
        active_agent: Name of the currently active agent.
        handoff_history: List of (from_agent, to_agent, reason) tuples.
        shared_context: Data shared between all agents.
    """

    active_agent: str
    handoff_history: list[tuple[str, str, str]]
    shared_context: dict


class SupervisorState(AgentState):
    """State for supervisor-worker patterns.

    The supervisor delegates tasks to specialized workers and
    aggregates their results.

    Attributes:
        worker_results: Results from each worker keyed by worker name.
        pending_tasks: Tasks waiting to be assigned to workers.
        completed_tasks: Tasks that have been completed.
    """

    worker_results: dict[str, str]
    pending_tasks: list[str]
    completed_tasks: list[str]
