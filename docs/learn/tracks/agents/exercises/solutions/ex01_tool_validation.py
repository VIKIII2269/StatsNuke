"""Reference solutions for exercise A01."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
}


def validate(schema: dict[str, Any], value: Any, path: str = "input") -> list[str]:
    errors: list[str] = []
    kind = schema.get("type")
    if kind and not _TYPES[kind](value):
        return [f"{path}: must be {kind}, got {type(value).__name__} {value!r}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}, got {value!r}")
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: must be ≥ {schema['minimum']}, got {value}")
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{path}: must be ≤ {schema['maximum']}, got {value}")
    if kind == "object":
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}.{req}: is required")
        for key, sub in value.items():
            if key in props:
                errors += validate(props[key], sub, f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: unexpected field (allowed: {sorted(props)})")
    if kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors += validate(schema["items"], item, f"{path}[{i}]")
    return errors


def dispatch(
    tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], str]]],
    name: str,
    inp: dict[str, Any],
) -> tuple[str, bool]:
    if name not in tools:
        return f"unknown tool {name!r}; available: {sorted(tools)}", True
    schema, fn = tools[name]
    errors = validate(schema, inp)
    if errors:
        return "invalid input: " + "; ".join(errors), True
    try:
        return fn(inp), False
    except Exception as exc:  # report to the model, never crash the loop
        return f"tool failed: {exc}", True
