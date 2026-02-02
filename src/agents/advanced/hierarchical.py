"""Hierarchical multi-agent team structure.

This module implements a hierarchical organization where:
- A top-level manager coordinates the overall task
- Team leads manage specific domains
- Workers execute individual tasks

This pattern is useful for complex projects that require
coordination across multiple specialized areas.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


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


class HierarchicalState(TypedDict):
    """State for hierarchical team execution."""

    messages: Annotated[list[BaseMessage], add_messages]
    current_task: str
    team_assignments: dict[str, list[str]]  # team -> [tasks]
    team_results: dict[str, str]  # team -> result
    phase: str  # "planning", "execution", "synthesis"
    requires_approval: bool
    approved: bool


def create_hierarchical_team(
    model,
    teams: dict[str, str] | None = None,
    require_approval: bool = False,
):
    """Create a hierarchical multi-agent team.

    Args:
        model: A LangChain chat model.
        teams: Dict of team_name -> team_description. Defaults to
            research, engineering, and writing teams.
        require_approval: If True, pause for human approval before execution.

    Returns:
        A compiled LangGraph with hierarchical team structure.

    Example:
        >>> from langchain_anthropic import ChatAnthropic
        >>> model = ChatAnthropic(model="claude-sonnet-4-20250514")
        >>> team = create_hierarchical_team(model, require_approval=True)
        >>> # First invoke to get plan
        >>> result = team.invoke({
        ...     "messages": [HumanMessage(content="Build a web scraper")],
        ...     "current_task": "Build web scraper",
        ...     "team_assignments": {},
        ...     "team_results": {},
        ...     "phase": "planning",
        ...     "requires_approval": True,
        ...     "approved": False
        ... })
        >>> # Check the plan, then approve
        >>> result["approved"] = True
        >>> final = team.invoke(result)
    """
    if teams is None:
        teams = {
            "research": "Investigates requirements, finds relevant resources and best practices",
            "engineering": "Designs technical solutions and writes code",
            "writing": "Creates documentation and user-facing content",
        }

    manager_prompt = f"""You are a project manager coordinating a team to complete complex tasks.

Your teams:
{chr(10).join(f"- {name}: {desc}" for name, desc in teams.items())}

Your responsibilities:
1. PLANNING: Break down the task and assign work to teams
2. COORDINATION: Ensure teams have what they need
3. SYNTHESIS: Combine team outputs into a final deliverable

When planning, respond with a JSON object:
{{"assignments": {{"team_name": ["task1", "task2"], ...}}}}

When synthesizing, provide the final comprehensive response."""

    def manager_planning_node(state: HierarchicalState) -> dict:
        """Manager creates the execution plan."""
        messages = state["messages"]

        plan_messages = [
            SystemMessage(content=manager_prompt),
            *messages,
            HumanMessage(content="Create a plan by assigning tasks to your teams. Respond with JSON assignments."),
        ]

        response = model.invoke(plan_messages)

        # Parse assignments
        import json

        content = extract_text_content(response.content)
        assignments = {}

        # Find JSON by matching from first { to last }
        first_brace = content.find('{')
        last_brace = content.rfind('}')
        if first_brace != -1 and last_brace > first_brace:
            try:
                parsed = json.loads(content[first_brace:last_brace + 1])
                if "assignments" in parsed:
                    assignments = parsed["assignments"]
            except json.JSONDecodeError:
                pass

        # Validate team names
        valid_assignments = {
            team: tasks
            for team, tasks in assignments.items()
            if team in teams and isinstance(tasks, list)
        }

        return {
            "messages": [response],
            "team_assignments": valid_assignments,
            "phase": "awaiting_approval" if state.get("requires_approval") else "execution",
        }

    def approval_node(state: HierarchicalState) -> dict:
        """Check if human has approved the plan."""
        if state.get("approved"):
            return {"phase": "execution"}
        # Stay in awaiting_approval - human needs to set approved=True
        return {
            "messages": [
                AIMessage(
                    content="Plan ready for review. Set 'approved': True in state to proceed."
                )
            ]
        }

    def team_execution_node(state: HierarchicalState) -> dict:
        """Execute assigned tasks for each team."""
        assignments = state.get("team_assignments", {})
        results = {}

        for team_name, tasks in assignments.items():
            if not tasks:
                continue

            team_desc = teams.get(team_name, "specialized team")
            team_prompt = f"""You are the {team_name} team. Your role: {team_desc}

Complete the following assigned tasks thoroughly:
{chr(10).join(f"- {task}" for task in tasks)}

Provide a comprehensive response covering all assigned tasks."""

            team_messages = [
                SystemMessage(content=team_prompt),
                HumanMessage(content=f"Complete your assigned tasks for: {state.get('current_task', 'the project')}"),
            ]

            response = model.invoke(team_messages)
            results[team_name] = extract_text_content(response.content)

        return {
            "team_results": results,
            "phase": "synthesis",
        }

    def synthesis_node(state: HierarchicalState) -> dict:
        """Manager synthesizes team outputs into final deliverable."""
        results = state.get("team_results", {})
        original_task = state.get("current_task", "")

        results_summary = "\n\n".join(
            f"## {team} Team Results\n{result}"
            for team, result in results.items()
        )

        synth_messages = [
            SystemMessage(content=manager_prompt),
            HumanMessage(
                content=f"""Original task: {original_task}

Team outputs:
{results_summary}

Synthesize these into a final, cohesive deliverable that fully addresses the original task."""
            ),
        ]

        response = model.invoke(synth_messages)

        return {
            "messages": [response],
            "phase": "complete",
        }

    def route_by_phase(state: HierarchicalState) -> Literal["approval", "execute", "synthesize", "end"]:
        """Route based on current phase."""
        phase = state.get("phase", "planning")

        if phase == "awaiting_approval":
            if state.get("approved"):
                return "execute"
            return "approval"
        elif phase == "execution":
            return "execute"
        elif phase == "synthesis":
            return "synthesize"
        elif phase == "complete":
            return "end"

        return "end"

    # Build graph
    graph = StateGraph(HierarchicalState)

    graph.add_node("plan", manager_planning_node)
    graph.add_node("approval", approval_node)
    graph.add_node("execute", team_execution_node)
    graph.add_node("synthesize", synthesis_node)

    graph.set_entry_point("plan")

    graph.add_conditional_edges(
        "plan",
        route_by_phase,
        {
            "approval": "approval",
            "execute": "execute",
            "synthesize": "synthesize",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "approval",
        lambda s: "execute" if s.get("approved") else "end",
        {"execute": "execute", "end": END},
    )

    graph.add_edge("execute", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
