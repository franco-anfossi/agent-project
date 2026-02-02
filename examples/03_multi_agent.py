#!/usr/bin/env python3
"""Example 03: Multi-Agent Systems

This example demonstrates multi-agent patterns:
1. Supervisor-Worker: A supervisor delegates to specialized workers
2. Handoffs: Agents can pass tasks to each other

Key concepts:
- Agent routing and delegation
- Specialized vs generalist agents
- Shared state between agents

Run with: python examples/03_multi_agent.py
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

        return ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    else:
        raise RuntimeError("No API key found")


def demo_workers():
    """Demo individual worker agents."""
    print("\n" + "=" * 60)
    print("WORKER AGENTS DEMO")
    print("=" * 60)

    from agents.multi.workers import create_worker_agent

    model = get_model()

    # Create specialized workers
    researcher = create_worker_agent(model, "researcher")
    calculator = create_worker_agent(model, "calculator")
    writer = create_worker_agent(model, "writer")

    # Test each worker
    worker_tasks = [
        ("researcher", researcher, "Search for information about Python async programming"),
        ("calculator", calculator, "Calculate the compound interest on $1000 at 5% for 10 years"),
        ("writer", writer, "Write a short haiku about programming"),
    ]

    for name, worker, task in worker_tasks:
        print(f"\n📋 {name.upper()} WORKER")
        print(f"   Task: {task}")
        print("-" * 40)

        result = worker.invoke(
            {
                "messages": [HumanMessage(content=task)],
                "current_task": task,
                "iteration_count": 0,
            }
        )

        # Get final response
        for msg in reversed(result["messages"]):
            if hasattr(msg, "content") and msg.content:
                response = extract_text(msg.content)
                if len(response) > 300:
                    response = response[:300] + "..."
                print(f"   Response: {response}")
                break


def demo_supervisor():
    """Demo the supervisor-worker pattern."""
    print("\n" + "=" * 60)
    print("SUPERVISOR-WORKER DEMO")
    print("=" * 60)

    from agents.multi.supervisor import create_supervisor_agent

    model = get_model()
    supervisor = create_supervisor_agent(model)

    # A task that requires multiple specialists
    task = "What is 15% of 847.50? Then search for information about percentage calculations."

    print(f"\n📝 Task: {task}")
    print("-" * 40)

    result = supervisor.invoke(
        {
            "messages": [HumanMessage(content=task)],
            "current_task": task,
            "iteration_count": 0,
            "worker_results": {},
            "pending_tasks": [],
            "completed_tasks": [],
        }
    )

    print("\n📊 Worker Results:")
    for worker, output in result.get("worker_results", {}).items():
        print(f"\n   {worker}:")
        output_preview = output[:200] + "..." if len(output) > 200 else output
        for line in output_preview.split("\n"):
            print(f"      {line}")

    print("\n📝 Completed Tasks:")
    for task in result.get("completed_tasks", []):
        print(f"   ✓ {task}")

    print("\n🎯 Final Response:")
    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content:
            response = extract_text(msg.content)
            if len(response) > 500:
                response = response[:500] + "..."
            print(f"   {response}")
            break

    print("""
┌─────────────────────────────────────────────────────────┐
│                  SUPERVISOR PATTERN                      │
│                                                          │
│                   ┌──────────┐                          │
│                   │Supervisor│                          │
│                   └────┬─────┘                          │
│              ┌─────────┼─────────┐                      │
│              ▼         ▼         ▼                      │
│         ┌────────┐┌────────┐┌────────┐                  │
│         │Research││Calculate││ Write  │                  │
│         │ Worker ││ Worker ││ Worker │                  │
│         └────────┘└────────┘└────────┘                  │
└─────────────────────────────────────────────────────────┘
""")


def main():
    print("\n" + "🤖 " * 20)
    print("MULTI-AGENT SYSTEMS DEMO")
    print("🤖 " * 20)

    demo_workers()
    demo_supervisor()

    print("\n✅ Demo complete!")


if __name__ == "__main__":
    main()
