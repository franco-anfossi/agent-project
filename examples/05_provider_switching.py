#!/usr/bin/env python3
"""Example 05: Provider Switching with LiteLLM

This example demonstrates how to use LiteLLM to switch between
different LLM providers without changing your code. This is useful for:
- Cost optimization (use cheaper models for simple tasks)
- Fallback chains (try Claude, fall back to GPT if rate limited)
- A/B testing different models

Key concepts:
- LiteLLM as a universal interface
- Provider-agnostic agent code
- Fallback strategies

Run with: python examples/05_provider_switching.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv

load_dotenv()


def create_litellm_model(provider: str = "anthropic", model: str | None = None):
    """Create a LiteLLM-compatible model for any provider.

    LiteLLM uses a unified format: "provider/model_name"

    Args:
        provider: One of "anthropic", "openai", "google", "mistral", etc.
        model: Specific model name. If None, uses provider default.

    Returns:
        A LangChain chat model using LiteLLM.
    """
    from langchain_community.chat_models import ChatLiteLLM

    # Provider defaults
    defaults = {
        "anthropic": "anthropic/claude-sonnet-4-20250514",
        "openai": "openai/gpt-4o",
        "google": "gemini/gemini-1.5-pro",
        "mistral": "mistral/mistral-large-latest",
    }

    if model is None:
        model = defaults.get(provider, f"{provider}/default")

    # LiteLLM automatically handles API keys from environment
    return ChatLiteLLM(model=model, temperature=0)


def demo_provider_switching():
    """Demo switching between providers."""
    print("\n" + "=" * 60)
    print("PROVIDER SWITCHING DEMO")
    print("=" * 60)

    from agents.simple.single_agent import create_single_agent
    from langchain_core.messages import HumanMessage

    task = "What is 42 + 17?"

    # Try each available provider
    providers_to_try = []

    if os.getenv("ANTHROPIC_API_KEY"):
        providers_to_try.append(("anthropic", "Claude"))
    if os.getenv("OPENAI_API_KEY"):
        providers_to_try.append(("openai", "GPT-4"))
    if os.getenv("GOOGLE_API_KEY"):
        providers_to_try.append(("google", "Gemini"))

    if not providers_to_try:
        print("No API keys found! Set at least one of:")
        print("  ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY")
        return

    print(f"\n📝 Same task across providers: {task}\n")

    for provider, name in providers_to_try:
        print(f"\n{'─' * 40}")
        print(f"🤖 Provider: {name} ({provider})")
        print("─" * 40)

        try:
            model = create_litellm_model(provider)
            agent = create_single_agent(model)

            result = agent.invoke(
                {
                    "messages": [HumanMessage(content=task)],
                    "current_task": task,
                    "iteration_count": 0,
                }
            )

            # Get final answer
            for msg in reversed(result["messages"]):
                if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
                    print(f"   Answer: {msg.content[:200]}")
                    break

        except Exception as e:
            print(f"   ❌ Error: {e}")


def demo_fallback_chain():
    """Demo fallback chain when a provider fails."""
    print("\n" + "=" * 60)
    print("FALLBACK CHAIN DEMO")
    print("=" * 60)

    from langchain_core.messages import HumanMessage

    # List of models to try in order
    fallback_chain = []
    if os.getenv("ANTHROPIC_API_KEY"):
        fallback_chain.append(("anthropic/claude-sonnet-4-20250514", "Claude Sonnet"))
    if os.getenv("OPENAI_API_KEY"):
        fallback_chain.append(("openai/gpt-4o-mini", "GPT-4 Mini"))  # Cheaper fallback
    if os.getenv("GOOGLE_API_KEY"):
        fallback_chain.append(("gemini/gemini-1.5-flash", "Gemini Flash"))  # Fast fallback

    if not fallback_chain:
        print("No API keys found!")
        return

    print("\n📋 Fallback chain (in order):")
    for model, name in fallback_chain:
        print(f"   1. {name} ({model})")

    task = "Write a one-sentence summary of what machine learning is."

    print(f"\n📝 Task: {task}")
    print("-" * 40)

    for model_id, name in fallback_chain:
        print(f"\n🔄 Trying {name}...")

        try:
            from langchain_community.chat_models import ChatLiteLLM
            from agents.simple.single_agent import create_single_agent

            model = ChatLiteLLM(model=model_id, temperature=0)
            agent = create_single_agent(model)

            result = agent.invoke(
                {
                    "messages": [HumanMessage(content=task)],
                    "current_task": task,
                    "iteration_count": 0,
                }
            )

            for msg in reversed(result["messages"]):
                if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
                    print(f"   ✅ Success with {name}!")
                    print(f"   Response: {msg.content[:300]}")
                    return  # Success, stop trying

        except Exception as e:
            print(f"   ❌ Failed: {e}")
            print("   Falling back to next provider...")

    print("\n❌ All providers failed!")


def demo_model_comparison():
    """Compare responses from different models."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON DEMO")
    print("=" * 60)

    from langchain_core.messages import HumanMessage

    # Models to compare (smaller/faster versions for cost)
    models = []
    if os.getenv("ANTHROPIC_API_KEY"):
        models.append(("anthropic/claude-3-haiku-20240307", "Claude Haiku (fast)"))
    if os.getenv("OPENAI_API_KEY"):
        models.append(("openai/gpt-4o-mini", "GPT-4 Mini (cheap)"))
    if os.getenv("GOOGLE_API_KEY"):
        models.append(("gemini/gemini-1.5-flash", "Gemini Flash (fast)"))

    if len(models) < 2:
        print("Need at least 2 API keys to compare models")
        return

    task = "In exactly one sentence, explain why the sky is blue."

    print(f"\n📝 Task: {task}")
    print(f"   Comparing {len(models)} models...\n")

    results = []

    for model_id, name in models:
        try:
            from langchain_community.chat_models import ChatLiteLLM

            model = ChatLiteLLM(model=model_id, temperature=0)
            response = model.invoke([HumanMessage(content=task)])
            results.append((name, response.content))
        except Exception as e:
            results.append((name, f"Error: {e}"))

    print("─" * 40)
    for name, response in results:
        print(f"\n🤖 {name}:")
        print(f"   {response[:200]}")

    print("""
┌────────────────────────────────────────────────────────┐
│              PROVIDER SWITCHING                         │
│                                                         │
│  Same Code → Different Providers                        │
│                                                         │
│      ┌─────────┐                                       │
│      │  Agent  │                                       │
│      └────┬────┘                                       │
│           │                                            │
│           ▼                                            │
│      ┌─────────┐                                       │
│      │ LiteLLM │ (universal interface)                 │
│      └────┬────┘                                       │
│     ┌─────┼─────┐                                      │
│     ▼     ▼     ▼                                      │
│  ┌─────┐┌─────┐┌─────┐                                │
│  │Claude││ GPT ││Gemini│                               │
│  └─────┘└─────┘└─────┘                                │
└────────────────────────────────────────────────────────┘
""")


def main():
    print("\n" + "🔄 " * 20)
    print("PROVIDER SWITCHING WITH LITELLM")
    print("🔄 " * 20)

    demo_provider_switching()
    demo_fallback_chain()
    demo_model_comparison()

    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)
    print("""
Key takeaways:
✅ Same agent code works with any provider
✅ Easy fallback chains for reliability
✅ Compare models without code changes
✅ Optimize cost by using cheaper models where appropriate

LiteLLM supports 100+ providers including:
- Anthropic (Claude)
- OpenAI (GPT-4, GPT-3.5)
- Google (Gemini, PaLM)
- Mistral, Cohere, AWS Bedrock, Azure, local models, and more!
""")


if __name__ == "__main__":
    main()
