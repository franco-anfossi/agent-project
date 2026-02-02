"""Tool definitions for agents.

Tools are functions that agents can call to interact with the world.
Each tool has a schema that describes its inputs and outputs, which
the LLM uses to decide when and how to call it.
"""

import math
from datetime import UTC, datetime

from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression.

    Supports basic arithmetic (+, -, *, /), powers (**), and common
    math functions (sqrt, sin, cos, tan, log, exp, abs).

    Args:
        expression: A mathematical expression to evaluate.
            Examples: "2 + 2", "sqrt(16)", "sin(3.14159 / 2)"

    Returns:
        The result as a string, or an error message if evaluation fails.
    """
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "exp": math.exp,
        "abs": abs,
        "pi": math.pi,
        "e": math.e,
    }

    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time.

    Args:
        timezone: Timezone name (currently only UTC is supported).

    Returns:
        Current date and time as a formatted string.
    """
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC")


@tool
def search_web(query: str) -> str:
    """Search the web for information (simulated).

    This is a mock implementation for learning purposes.
    In production, you would integrate with a real search API
    like Tavily, Serper, or Google Search.

    Args:
        query: The search query.

    Returns:
        Simulated search results.
    """
    mock_results = {
        "weather": "Current weather: Sunny, 72°F (22°C). Forecast: Clear skies expected.",
        "news": "Top headlines: Technology advances continue. Markets remain stable.",
        "python": "Python is a high-level programming language known for readability.",
        "langgraph": "LangGraph is a library for building stateful, multi-agent applications with LLMs.",
    }

    query_lower = query.lower()
    for keyword, result in mock_results.items():
        if keyword in query_lower:
            return f"Search results for '{query}':\n{result}"

    return f"Search results for '{query}':\nNo specific results found. This is a simulated search."


@tool
def read_file(filepath: str) -> str:
    """Read contents of a file.

    Args:
        filepath: Path to the file to read.

    Returns:
        File contents or error message.
    """
    try:
        with open(filepath) as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: File not found: {filepath}"
    except PermissionError:
        return f"Error: Permission denied: {filepath}"
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(filepath: str, content: str) -> str:
    """Write content to a file.

    Args:
        filepath: Path to the file to write.
        content: Content to write to the file.

    Returns:
        Success message or error.
    """
    try:
        with open(filepath, "w") as f:
            f.write(content)
        return f"Successfully wrote to {filepath}"
    except PermissionError:
        return f"Error: Permission denied: {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"


# Tool collections for different agent types
BASIC_TOOLS = [calculator, get_current_time, search_web]
FILE_TOOLS = [read_file, write_file]
ALL_TOOLS = BASIC_TOOLS + FILE_TOOLS
