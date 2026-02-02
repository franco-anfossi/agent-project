#!/usr/bin/env python3
"""Example 01: Basic Tool Use

This is the simplest possible agent example - a single agent with
access to a few tools. It demonstrates the core ReAct loop:

1. User gives task
2. Agent thinks about what to do
3. Agent calls a tool (if needed)
4. Agent observes the result
5. Repeat until task is complete

Run with: python examples/01_basic_tool_use.py
"""

import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage

# Load API keys from .env file
load_dotenv()


def main():
    # Choose your provider by uncommenting one of these:

    # Option 1: Anthropic (Claude)
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
        print("Using Anthropic Claude")

    # Option 2: OpenAI
    elif os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="gpt-4o", temperature=0)
        print("Using OpenAI GPT-4")

    # Option 3: Google
    elif os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
        print("Using Google Gemini")

    else:
        print("No API key found. Set one of:")
        print("  ANTHROPIC_API_KEY")
        print("  OPENAI_API_KEY")
        print("  GOOGLE_API_KEY")
        sys.exit(1)

    # Create the agent
    from agents.simple.single_agent import create_single_agent

    agent = create_single_agent(model)

    # Example tasks to try
    tasks = [
        "What is the square root of 144?",
        "What time is it right now?",
        "Search for information about LangGraph",
    ]

    print("\n" + "=" * 60)
    print("BASIC TOOL USE DEMO")
    print("=" * 60)

    for task in tasks:
        print(f"\n📝 Task: {task}")
        print("-" * 40)

        # Run the agent
        result = agent.invoke(
            {
                "messages": [HumanMessage(content=task)],
                "current_task": task,
                "iteration_count": 0,
            }
        )

        # Print the conversation
        for msg in result["messages"]:
            role = msg.__class__.__name__.replace("Message", "")
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                print(f"🤖 {role}: [Calling tools: {[tc['name'] for tc in msg.tool_calls]}]")
            elif isinstance(msg, ToolMessage):
                print(f"🔧 Tool ({msg.name}): {msg.content[:100]}...")
            else:
                content = msg.content
                if len(content) > 200:
                    content = content[:200] + "..."
                print(f"{'👤' if role == 'Human' else '🤖'} {role}: {content}")

        print("-" * 40)

    print("\n✅ Demo complete!")


if __name__ == "__main__":
    main()
