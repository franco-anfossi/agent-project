#!/usr/bin/env python3
"""Example 04: Full Orchestration

This example demonstrates advanced orchestration patterns:
1. Hierarchical teams with manager coordination
2. Parallel task execution
3. Human-in-the-loop approval flows

Key concepts:
- Complex multi-agent coordination
- Parallel vs sequential execution
- Human approval gates

Run with: python examples/04_full_orchestration.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv()


def extract_text(content) -> str:
    """Extract plain text from message content (handles Gemini's structured format)."""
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


def get_model():
    """Get an LLM model based on available API keys."""
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    elif os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o", temperature=0)
    elif os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    else:
        raise RuntimeError("No API key found")


def demo_parallel_execution():
    """Demo parallel task decomposition and execution."""
    print("\n" + "=" * 60)
    print("PARALLEL EXECUTION DEMO")
    print("=" * 60)

    from agents.advanced.parallel import create_parallel_agent

    model = get_model()
    parallel_agent = create_parallel_agent(model, max_parallel=3)

    # A task that can be parallelized
    task = "Compare the mathematical constants pi, e, and the golden ratio. For each, give its approximate value and one interesting fact."

    print(f"\n📝 Task: {task}")
    print("-" * 40)

    result = parallel_agent.invoke(
        {
            "messages": [HumanMessage(content=task)],
            "subtasks": [],
            "subtask_results": {},
            "final_answer": "",
        }
    )

    print("\n📋 Decomposed into subtasks:")
    for subtask in result.get("subtasks", []):
        print(f"   • {subtask}")

    print("\n📊 Subtask Results:")
    for key, value in result.get("subtask_results", {}).items():
        text = extract_text(value)
        preview = text[:150] + "..." if len(text) > 150 else text
        print(f"\n   {key}:")
        for line in preview.split("\n"):
            print(f"      {line}")

    print("\n🎯 Synthesized Answer:")
    answer = extract_text(result.get("final_answer", ""))
    if len(answer) > 500:
        answer = answer[:500] + "..."
    print(f"   {answer}")

    print("""
┌────────────────────────────────────────────────────────┐
│                 PARALLEL EXECUTION                      │
│                                                         │
│                  ┌──────────┐                          │
│                  │Decompose │                          │
│                  └────┬─────┘                          │
│           ┌──────────┼──────────┐                      │
│           ▼          ▼          ▼                      │
│      ┌────────┐ ┌────────┐ ┌────────┐                  │
│      │Task 1  │ │Task 2  │ │Task 3  │  (parallel)      │
│      └────┬───┘ └────┬───┘ └────┬───┘                  │
│           └──────────┼──────────┘                      │
│                      ▼                                 │
│                ┌──────────┐                            │
│                │Synthesize│                            │
│                └──────────┘                            │
└────────────────────────────────────────────────────────┘
""")


def demo_hierarchical_team():
    """Demo hierarchical team organization."""
    print("\n" + "=" * 60)
    print("HIERARCHICAL TEAM DEMO")
    print("=" * 60)

    from agents.advanced.hierarchical import create_hierarchical_team

    model = get_model()

    # Create team WITHOUT approval (auto-execute)
    team = create_hierarchical_team(
        model,
        teams={
            "research": "Investigates and gathers information",
            "analysis": "Analyzes data and draws conclusions",
            "writing": "Creates clear written outputs",
        },
        require_approval=False,
    )

    task = "Explain how neural networks learn, covering the basic concepts and why they're effective."

    print(f"\n📝 Task: {task}")
    print("-" * 40)

    result = team.invoke(
        {
            "messages": [HumanMessage(content=task)],
            "current_task": task,
            "team_assignments": {},
            "team_results": {},
            "phase": "planning",
            "requires_approval": False,
            "approved": True,  # Auto-approved since require_approval=False
        }
    )

    print("\n📋 Team Assignments:")
    for team_name, tasks in result.get("team_assignments", {}).items():
        print(f"\n   {team_name}:")
        for t in tasks:
            print(f"      • {t}")

    print("\n📊 Team Results:")
    for team_name, output in result.get("team_results", {}).items():
        text = extract_text(output)
        preview = text[:200] + "..." if len(text) > 200 else text
        print(f"\n   {team_name}:")
        for line in preview.split("\n")[:5]:
            print(f"      {line}")

    print("\n🎯 Final Deliverable:")
    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content:
            response = extract_text(msg.content)
            if len(response) > 600:
                response = response[:600] + "..."
            print(f"   {response}")
            break

    print("""
┌────────────────────────────────────────────────────────┐
│               HIERARCHICAL TEAM                         │
│                                                         │
│                  ┌──────────┐                          │
│                  │ Manager  │ (plans & synthesizes)    │
│                  └────┬─────┘                          │
│           ┌──────────┼──────────┐                      │
│           ▼          ▼          ▼                      │
│      ┌────────┐ ┌────────┐ ┌────────┐                  │
│      │Research│ │Analysis│ │Writing │ (teams)          │
│      │  Team  │ │  Team  │ │  Team  │                  │
│      └────────┘ └────────┘ └────────┘                  │
└────────────────────────────────────────────────────────┘
""")


def demo_human_in_the_loop():
    """Demo human approval flow (simulated)."""
    print("\n" + "=" * 60)
    print("HUMAN-IN-THE-LOOP DEMO (Simulated)")
    print("=" * 60)

    from agents.advanced.hierarchical import create_hierarchical_team

    model = get_model()

    # Create team WITH approval required
    team = create_hierarchical_team(
        model,
        require_approval=True,
    )

    task = "Create a brief project plan for building a REST API."

    print(f"\n📝 Task: {task}")
    print("-" * 40)

    # First invoke - gets the plan
    print("\n🔄 Phase 1: Planning...")
    result = team.invoke(
        {
            "messages": [HumanMessage(content=task)],
            "current_task": task,
            "team_assignments": {},
            "team_results": {},
            "phase": "planning",
            "requires_approval": True,
            "approved": False,
        }
    )

    print("\n📋 Plan for Approval:")
    for team_name, tasks in result.get("team_assignments", {}).items():
        print(f"\n   {team_name}:")
        for t in tasks:
            print(f"      • {t}")

    print("\n⏸️  [In real usage, human would review plan here]")
    print("   Simulating approval...")

    # Second invoke - with approval
    print("\n🔄 Phase 2: Executing approved plan...")
    result["approved"] = True
    final_result = team.invoke(result)

    print("\n✅ Execution complete!")
    print("\n🎯 Final Output:")
    for msg in reversed(final_result["messages"]):
        if hasattr(msg, "content") and msg.content:
            response = extract_text(msg.content)
            if len(response) > 400:
                response = response[:400] + "..."
            print(f"   {response}")
            break

    print("""
┌────────────────────────────────────────────────────────┐
│              HUMAN-IN-THE-LOOP                          │
│                                                         │
│   ┌──────┐    ┌──────────┐    ┌─────────┐    ┌──────┐  │
│   │ Plan │───▶│  Human   │───▶│ Execute │───▶│ Done │  │
│   └──────┘    │ Approval │    └─────────┘    └──────┘  │
│               └──────────┘                              │
│                    │                                    │
│                    ▼ (if rejected)                      │
│               ┌──────────┐                              │
│               │  Revise  │                              │
│               └──────────┘                              │
└────────────────────────────────────────────────────────┘
""")


def main():
    print("\n" + "🚀 " * 20)
    print("FULL ORCHESTRATION DEMO")
    print("🚀 " * 20)

    demo_parallel_execution()
    demo_hierarchical_team()
    demo_human_in_the_loop()

    print("\n" + "=" * 60)
    print("ALL DEMOS COMPLETE!")
    print("=" * 60)
    print("""
You've now seen:
✅ Parallel execution - decompose and run tasks concurrently
✅ Hierarchical teams - managers coordinating specialized teams
✅ Human-in-the-loop - approval gates for critical decisions

Next steps:
1. Try modifying the examples with different tasks
2. Add your own tools and workers
3. Build a real application using these patterns
""")


if __name__ == "__main__":
    main()
