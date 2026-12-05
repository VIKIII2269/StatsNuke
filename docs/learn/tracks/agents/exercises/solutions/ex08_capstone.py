"""Reference solution for exercise A08: the agent loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def run_agent(
    client: Any,
    task_text: str,
    tools: dict[str, Callable[[dict[str, Any]], str]],
    max_steps: int = 8,
) -> tuple[str, list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task_text}]
    trace: list[dict[str, Any]] = []
    specs = [{"name": n} for n in tools]
    for _ in range(max_steps):
        response = client.create(messages=messages, tools=specs)
        messages.append({"role": "assistant", "content": response["content"]})
        reason = response["stop_reason"]
        if reason == "end_turn":
            return "".join(b["text"] for b in response["content"] if b["type"] == "text"), trace
        if reason == "max_tokens":
            return "[cut off at max_tokens]", trace
        if reason == "refusal":
            return "[declined]", trace
        results = []
        for block in response["content"]:
            if block["type"] != "tool_use":
                continue
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block["id"]}
            fn = tools.get(block["name"])
            try:
                if fn is None:
                    raise KeyError(f"unknown tool {block['name']!r}; available: {sorted(tools)}")
                result["content"] = fn(block["input"])
                ok = True
            except Exception as exc:  # every failure becomes an error result
                result["content"] = f"{type(exc).__name__}: {exc}"
                result["is_error"] = True
                ok = False
            trace.append({"tool": block["name"], "ok": ok})
            results.append(result)
        messages.append({"role": "user", "content": results})
    return "[stopped: step limit]", trace
