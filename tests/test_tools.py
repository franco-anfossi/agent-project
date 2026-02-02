"""Tests for base tools."""

import pytest

# Import the actual tool functions (not the decorated versions)
from agents.base.tools import calculator, get_current_time, search_web


class TestCalculator:
    """Tests for the calculator tool."""

    def test_basic_arithmetic(self):
        """Test basic math operations."""
        assert calculator.invoke({"expression": "2 + 2"}) == "4"
        assert calculator.invoke({"expression": "10 - 3"}) == "7"
        assert calculator.invoke({"expression": "4 * 5"}) == "20"
        assert calculator.invoke({"expression": "15 / 3"}) == "5.0"

    def test_complex_expressions(self):
        """Test more complex expressions."""
        assert calculator.invoke({"expression": "2 ** 10"}) == "1024"
        assert calculator.invoke({"expression": "(10 + 5) * 2"}) == "30"

    def test_math_functions(self):
        """Test built-in math functions."""
        assert calculator.invoke({"expression": "sqrt(16)"}) == "4.0"
        assert calculator.invoke({"expression": "abs(-5)"}) == "5"

    def test_constants(self):
        """Test math constants."""
        result = float(calculator.invoke({"expression": "pi"}))
        assert 3.14 < result < 3.15

    def test_invalid_expression(self):
        """Test error handling for invalid input."""
        result = calculator.invoke({"expression": "invalid"})
        assert "Error" in result

    def test_security(self):
        """Test that dangerous operations are blocked."""
        # Should not be able to import or access builtins
        result = calculator.invoke({"expression": "__import__('os')"})
        assert "Error" in result


class TestGetCurrentTime:
    """Tests for the get_current_time tool."""

    def test_returns_time_string(self):
        """Test that it returns a properly formatted time string."""
        result = get_current_time.invoke({"timezone": "UTC"})
        assert "UTC" in result
        # Should have date format YYYY-MM-DD
        assert "-" in result
        # Should have time format HH:MM:SS
        assert ":" in result


class TestSearchWeb:
    """Tests for the search_web mock tool."""

    def test_returns_results(self):
        """Test that search returns something."""
        result = search_web.invoke({"query": "python programming"})
        assert "python" in result.lower()

    def test_weather_keyword(self):
        """Test weather keyword matching."""
        result = search_web.invoke({"query": "weather forecast"})
        assert "weather" in result.lower()

    def test_unknown_query(self):
        """Test handling of unknown queries."""
        result = search_web.invoke({"query": "xyzzy123abc"})
        assert "results" in result.lower()
