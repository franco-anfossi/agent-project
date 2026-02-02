"""Supervisor agent for orchestrating multiple workers.

The supervisor pattern is a common multi-agent architecture where
a central agent:
1. Receives tasks from the user
2. Breaks them down into subtasks
3. Delegates subtasks to specialized workers
4. Aggregates and synthesizes results

This is useful when different parts of a task require different
expertise or tools.
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agents.base.state import SupervisorState
from agents.multi.workers import create_worker_agent


def extract_text_content(content) -> str:
    """Extract plain text from message content.

    Handles both string content and structured content blocks
    (like those returned by Gemini).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Handle list of content blocks
        texts = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and "text" in block:
                texts.append(block["text"])
        return "\n".join(texts)
    return str(content)


def create_supervisor_agent(
    model,
    worker_types: list[str] | None = None,
):
    """Create a supervisor that delegates to worker agents.

    Args:
        model: A LangChain chat model for the supervisor and workers.
        worker_types: List of worker types to create. Defaults to
            ["researcher", "calculator", "writer"].

    Returns:
        A compiled LangGraph with supervisor orchestration.

    Example:
        >>> from langchain_anthropic import ChatAnthropic
        >>> model = ChatAnthropic(model="claude-sonnet-4-20250514")
        >>> supervisor = create_supervisor_agent(model)
        >>> result = supervisor.invoke({
        ...     "messages": [HumanMessage(content="Research and summarize recent AI news")],
        ...     "current_task": "Research AI news",
        ...     "iteration_count": 0,
        ...     "worker_results": {},
        ...     "pending_tasks": [],
        ...     "completed_tasks": []
        ... })
    """
    if worker_types is None:
        worker_types = ["researcher", "calculator", "writer"]

    # Create worker agents
    workers = {wtype: create_worker_agent(model, wtype) for wtype in worker_types}

    worker_descriptions = {
        "researcher": "searches for information and verifies facts",
        "calculator": "performs mathematical calculations",
        "writer": "synthesizes information into well-written content",
    }

    system_prompt = f"""You are a supervisor agent that delegates tasks to specialized workers.

Available workers:
{chr(10).join(f"- {w}: {worker_descriptions.get(w, 'specialized worker')}" for w in worker_types)}

Your job is to:
1. Analyze the user's request and identify ALL subtasks
2. Delegate each subtask to the appropriate worker ONE AT A TIME
3. After each worker completes, check if more delegations are needed
4. Once ALL subtasks are done, provide a FINAL ANSWER that synthesizes all results

To delegate a task, respond with ONLY a JSON object like:
{{"delegate_to": "worker_name", "task": "specific task description"}}

IMPORTANT RULES:
- Delegate ONE task at a time
- After receiving worker results, either delegate the next task OR provide a final answer
- When all work is done, write a complete final answer (no JSON, just natural text)
- The final answer should synthesize all worker results into a helpful response"""

    max_iterations = 10

    def supervisor_node(state: SupervisorState) -> dict:
        """Main supervisor reasoning node."""
        messages = state["messages"]
        worker_results = state.get("worker_results", {})
        completed_tasks = state.get("completed_tasks", [])
        iteration = state.get("iteration_count", 0)

        # Safety check for max iterations
        if iteration >= max_iterations:
            summary = "\n".join(
                f"- {worker}: {extract_text_content(result)[:200]}"
                for worker, result in worker_results.items()
            )
            return {
                "messages": [AIMessage(content=f"Here's what I found:\n{summary}")],
                "iteration_count": iteration,
            }

        # Get the original user request
        original_request = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                original_request = extract_text_content(msg.content)
                break

        # Build context for the supervisor
        context_parts = [f"Original request: {original_request}"]

        if completed_tasks:
            context_parts.append(f"Completed delegations: {completed_tasks}")

        if worker_results:
            results_summary = "\n".join(
                f"[{worker}]: {extract_text_content(result)}"
                for worker, result in worker_results.items()
            )
            context_parts.append(f"Worker results:\n{results_summary}")
            context_parts.append(
                "Check if the original request is fully addressed. "
                "If more work is needed, delegate another task. "
                "If complete, provide a final synthesized answer (no JSON)."
            )

        context_message = SystemMessage(content="\n\n".join(context_parts))

        invoke_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=original_request),
            context_message,
        ]

        response = model.invoke(invoke_messages)
        return {"messages": [response], "iteration_count": iteration + 1}

    def parse_delegation(state: SupervisorState) -> dict:
        """Parse supervisor response to extract delegation instructions."""
        last_message = state["messages"][-1]
        raw_content = last_message.content if isinstance(last_message, AIMessage) else ""
        content = extract_text_content(raw_content)

        # Try to parse delegation JSON
        import json
        import re

        json_match = re.search(r'\{[^}]+\}', content)
        if json_match:
            try:
                delegation = json.loads(json_match.group())
                if "delegate_to" in delegation and "task" in delegation:
                    pending = list(state.get("pending_tasks", []))
                    pending.append(f"{delegation['delegate_to']}:{delegation['task']}")
                    return {"pending_tasks": pending}
            except json.JSONDecodeError:
                pass

        return {}

    def execute_worker(state: SupervisorState) -> dict:
        """Execute the next pending worker task."""
        pending = list(state.get("pending_tasks", []))
        if not pending:
            return {}

        task_spec = pending.pop(0)
        worker_name, task = task_spec.split(":", 1)

        if worker_name not in workers:
            return {
                "worker_results": {
                    **state.get("worker_results", {}),
                    worker_name: f"Error: Unknown worker '{worker_name}'",
                },
                "pending_tasks": pending,
            }

        # Run the worker
        worker = workers[worker_name]
        worker_state = {
            "messages": [HumanMessage(content=task)],
            "current_task": task,
            "iteration_count": 0,
        }
        result = worker.invoke(worker_state)

        # Extract final response (handle structured content)
        final_response = ""
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                final_response = extract_text_content(msg.content)
                break

        completed = list(state.get("completed_tasks", []))
        completed.append(task_spec)

        return {
            "worker_results": {
                **state.get("worker_results", {}),
                worker_name: final_response,
            },
            "pending_tasks": pending,
            "completed_tasks": completed,
        }

    def route_supervisor(state: SupervisorState) -> Literal["parse", "worker", "end"]:
        """Determine next step after supervisor."""
        last_message = state["messages"][-1]
        raw_content = last_message.content if isinstance(last_message, AIMessage) else ""
        content = extract_text_content(raw_content)

        # Check for delegation pattern
        if '"delegate_to"' in content:
            return "parse"

        # Check for pending tasks
        if state.get("pending_tasks"):
            return "worker"

        return "end"

    def route_after_parse(state: SupervisorState) -> Literal["worker", "supervisor"]:
        """Route after parsing delegation."""
        if state.get("pending_tasks"):
            return "worker"
        return "supervisor"

    def route_after_worker(state: SupervisorState) -> Literal["worker", "supervisor"]:
        """Route after worker completes."""
        if state.get("pending_tasks"):
            return "worker"
        return "supervisor"

    # Build the graph
    graph = StateGraph(SupervisorState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("parse", parse_delegation)
    graph.add_node("worker", execute_worker)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {"parse": "parse", "worker": "worker", "end": END},
    )

    graph.add_conditional_edges(
        "parse",
        route_after_parse,
        {"worker": "worker", "supervisor": "supervisor"},
    )

    graph.add_conditional_edges(
        "worker",
        route_after_worker,
        {"worker": "worker", "supervisor": "supervisor"},
    )

    return graph.compile()
