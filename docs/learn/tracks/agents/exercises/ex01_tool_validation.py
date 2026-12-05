"""Exercise A01: validate tool inputs against a JSON Schema subset, and turn failures into results.

Run: uv run python docs/learn/tracks/agents/exercises/ex01_tool_validation.py
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from _check import run, task

WEATHER = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["city"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------ your tasks
def validate(schema: dict[str, Any], value: Any, path: str = "input") -> list[str]:
    """Return a list of human-readable errors ([] when valid). Support:
    type (object, string, integer, number, boolean, array; bool is NOT an integer/number),
    properties, required, additionalProperties: false, enum, minimum, maximum, items.
    Each message must start with the path, e.g. "input.days: must be ≤ 14, got 30"."""
    raise NotImplementedError


def dispatch(
    tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], str]]],
    name: str,
    inp: dict[str, Any],
) -> tuple[str, bool]:
    """Run tools[name] = (schema, fn) and return (content, is_error). Never raise:
    unknown tool → error listing the available tools; invalid input → the joined validation
    errors; an exception inside fn → "tool failed: <message>"."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("valid input passes")
def _() -> None:
    assert validate(WEATHER, {"city": "Paris", "days": 3, "unit": "celsius"}) == []
    assert validate(WEATHER, {"city": "Oslo", "tags": ["a", "b"]}) == []


@task("each kind of error is reported with its path")
def _() -> None:
    cases = {
        "required": {},
        "type": {"city": 5},
        "maximum": {"city": "x", "days": 30},
        "minimum": {"city": "x", "days": 0},
        "enum": {"city": "x", "unit": "kelvin"},
        "extra": {"city": "x", "colour": "red"},
        "items": {"city": "x", "tags": ["ok", 3]},
        "bool-not-int": {"city": "x", "days": True},
    }
    for label, value in cases.items():
        errors = validate(WEATHER, value)
        assert errors, f"{label}: expected an error"
        assert all(e.startswith("input") for e in errors), errors
    assert any("days" in e for e in validate(WEATHER, {"city": "x", "days": 30}))
    assert any("tags[1]" in e for e in validate(WEATHER, {"city": "x", "tags": ["ok", 3]}))


@task("dispatch never crashes")
def _() -> None:
    def weather(inp: dict[str, Any]) -> str:
        if inp["city"] == "Atlantis":
            raise LookupError("no such city")
        return f"{inp['city']}: 18°C"

    tools = {"get_weather": (WEATHER, weather)}
    assert dispatch(tools, "get_weather", {"city": "Paris"}) == ("Paris: 18°C", False)
    msg, err = dispatch(tools, "get_wether", {"city": "Paris"})
    assert err
    assert "get_weather" in msg
    msg, err = dispatch(tools, "get_weather", {"city": "Paris", "days": 99})
    assert err
    assert "14" in msg
    msg, err = dispatch(tools, "get_weather", {"city": "Atlantis"})
    assert err
    assert "no such city" in msg


run(globals())
