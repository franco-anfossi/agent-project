#!/usr/bin/env python3
"""Example 02: Understanding the Agent Loop

This example shows the agent loop in detail, with step-by-step
visualization of how the agent thinks, acts, and observes.

Key concepts demonstrated:
- The ReAct (Reasoning + Acting) pattern
- How tools are called and results incorporated
- How the agent decides when to stop

Run with: python examples/02_agent_loop.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

load_dotenv()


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

        return ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
    else:
        raise RuntimeError("No API key found")


def main():
    from agents.simple.single_agent import create_single_agent

    model = get_model()
    agent = create_single_agent(model)

    # A multi-step task that requires multiple tool calls
    task = """I need to solve this problem:
    1. What is 15% of 250?
    2. Add 42 to that result
    3. What is the square root of the final number?

    Show me each step."""

    print("\n" + "=" * 60)
    print("AGENT LOOP VISUALIZATION")
    print("=" * 60)
    print(f"\n📝 Task: {task}\n")

    # Use stream to see each step
    initial_state = {
        "messages": [HumanMessage(content=task)],
        "current_task": task,
        "iteration_count": 0,
    }

    step = 0
    for event in agent.stream(initial_state, stream_mode="updates"):
        step += 1
        print(f"\n{'─' * 40}")
        print(f"Step {step}")
        print("─" * 40)

        for node_name, updates in event.items():
            print(f"📍 Node: {node_name}")

            if "messages" in updates:
                for msg in updates["messages"]:
                    if isinstance(msg, AIMessage):
                        if msg.tool_calls:
                            print("🧠 THINK → ACT: Deciding to use tool(s)")
                            for tc in msg.tool_calls:
                                print(f"   └─ Calling: {tc['name']}({tc['args']})")
                        else:
                            print("🧠 THINK → RESPOND:")
                            content = msg.content
                            if len(content) > 300:
                                content = content[:300] + "..."
                            for line in content.split("\n"):
                                print(f"   {line}")

                    elif isinstance(msg, ToolMessage):
                        print(f"👁️ OBSERVE: Got result from {msg.name}")
                        result = msg.content
                        if len(result) > 100:
                            result = result[:100] + "..."
                        print(f"   └─ {result}")

            if "iteration_count" in updates:
                print(f"   Iteration: {updates['iteration_count']}")

    print("\n" + "=" * 60)
    print("LOOP COMPLETE")
    print("=" * 60)
    print("""
The agent loop follows this pattern:

    ┌──────────────────────────────────────┐
    │                                      │
    ▼                                      │
┌─────────┐    ┌─────────┐    ┌─────────┐  │
│  THINK  │───▶│   ACT   │───▶│ OBSERVE │──┘
│ (Agent) │    │ (Tools) │    │ (Agent) │
└─────────┘    └─────────┘    └─────────┘
    │
    │ (if done)
    ▼
┌─────────┐
│   END   │
└─────────┘
""")


if __name__ == "__main__":
    main()
