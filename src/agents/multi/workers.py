"""Specialized worker agents for multi-agent systems.

Workers are agents that focus on specific tasks. They receive
instructions from a supervisor and return their results. This
separation of concerns allows for more specialized and effective
agents.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.base.state import AgentState
from agents.base.tools import calculator, get_current_time, search_web


def create_worker_agent(
    model,
    worker_type: str,
    tools: list | None = None,
):
    """Create a specialized worker agent.

    Args:
        model: A LangChain chat model.
        worker_type: Type of worker - "researcher", "calculator", or "writer".
        tools: Optional custom tools. If None, uses type-appropriate defaults.

    Returns:
        A compiled LangGraph worker agent.
    """
    # Configure based on worker type
    configs = {
        "researcher": {
            "tools": [search_web, get_current_time],
            "system_prompt": """You are a research specialist. Your job is to:
1. Search for relevant information
2. Verify facts when possible
3. Summarize findings clearly

Always cite your sources and be clear about uncertainty.""",
        },
        "calculator": {
            "tools": [calculator],
            "system_prompt": """You are a calculation specialist. Your job is to:
1. Perform mathematical calculations accurately
2. Show your work step by step
3. Verify results when possible

Always double-check complex calculations.""",
        },
        "writer": {
            "tools": [],
            "system_prompt": """You are a writing specialist. Your job is to:
1. Synthesize information into clear prose
2. Structure content logically
3. Match the requested tone and format

Focus on clarity and accuracy.""",
        },
    }

    if worker_type not in configs:
        raise ValueError(f"Unknown worker type: {worker_type}. Choose from: {list(configs.keys())}")

    config = configs[worker_type]
    worker_tools = tools if tools is not None else config["tools"]
    system_prompt = config["system_prompt"]

    model_with_tools = model.bind_tools(worker_tools) if worker_tools else model

    def worker_node(state: AgentState) -> dict:
        """Process the assigned task."""
        messages = state["messages"]

        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + list(messages)

        response = model_with_tools.invoke(messages)
        return {"messages": [response], "iteration_count": state.get("iteration_count", 0) + 1}

    def should_continue(state: AgentState) -> str:
        """Check if more tool calls are needed."""
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "end"

    graph = StateGraph(AgentState)
    graph.add_node("worker", worker_node)

    if worker_tools:
        graph.add_node("tools", ToolNode(worker_tools))
        graph.add_conditional_edges(
            "worker",
            should_continue,
            {"tools": "tools", "end": END},
        )
        graph.add_edge("tools", "worker")
    else:
        graph.add_edge("worker", END)

    graph.set_entry_point("worker")

    return graph.compile()
