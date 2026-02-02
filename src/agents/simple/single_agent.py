"""Single agent implementation with LangGraph.

This module implements a basic agent that follows the ReAct pattern:
1. Reason about the current state and what to do next
2. Act by calling a tool (if needed)
3. Observe the tool result
4. Repeat until the task is complete

This is the foundation for understanding agent loops.
"""

from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.base.state import AgentState
from agents.base.tools import BASIC_TOOLS


def create_single_agent(
    model,
    tools: list | None = None,
    system_prompt: str | None = None,
    max_iterations: int = 10,
):
    """Create a single agent with the ReAct pattern.

    Args:
        model: A LangChain chat model (e.g., ChatAnthropic, ChatOpenAI).
        tools: List of tools the agent can use. Defaults to BASIC_TOOLS.
        system_prompt: Custom system prompt. Defaults to a general assistant prompt.
        max_iterations: Maximum number of reasoning loops before stopping.

    Returns:
        A compiled LangGraph that can be invoked with a task.

    Example:
        >>> from langchain_anthropic import ChatAnthropic
        >>> model = ChatAnthropic(model="claude-sonnet-4-20250514")
        >>> agent = create_single_agent(model)
        >>> result = agent.invoke({
        ...     "messages": [HumanMessage(content="What is 25 * 4?")],
        ...     "current_task": "Calculate 25 * 4",
        ...     "iteration_count": 0
        ... })
    """
    if tools is None:
        tools = BASIC_TOOLS

    if system_prompt is None:
        system_prompt = """You are a helpful assistant with access to tools.

When given a task:
1. Think about what you need to do
2. Use tools when they would help (don't use tools unnecessarily)
3. Provide a clear, helpful response

Available tools: calculator (math), get_current_time, search_web (information lookup)

Always explain your reasoning before using a tool."""

    # Bind tools to the model so it knows what's available
    model_with_tools = model.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        """The main agent reasoning node.

        Takes the current state, adds the system prompt if this is the first
        turn, and generates a response that may include tool calls.
        """
        messages = state["messages"]
        iteration = state.get("iteration_count", 0)

        # Check iteration limit
        if iteration >= max_iterations:
            return {
                "messages": [
                    AIMessage(
                        content="I've reached the maximum number of iterations. Here's what I've found so far based on our conversation."
                    )
                ],
                "iteration_count": iteration,
            }

        # Add system prompt if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + list(messages)

        # Get model response
        response = model_with_tools.invoke(messages)

        return {"messages": [response], "iteration_count": iteration + 1}

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        """Determine if we should continue to tools or end.

        If the last message has tool calls, route to the tools node.
        Otherwise, we're done.
        """
        messages = state["messages"]
        last_message = messages[-1]

        # Check if the model wants to use tools
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"

        return "end"

    # Build the graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    # Set entry point
    graph.set_entry_point("agent")

    # Add edges
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )
    # After tools, always go back to agent
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_agent(agent, task: str) -> list[BaseMessage]:
    """Convenience function to run an agent with a simple task string.

    Args:
        agent: A compiled agent graph.
        task: The task to perform.

    Returns:
        The final list of messages from the conversation.
    """
    initial_state = {
        "messages": [HumanMessage(content=task)],
        "current_task": task,
        "iteration_count": 0,
    }

    result = agent.invoke(initial_state)
    return result["messages"]
