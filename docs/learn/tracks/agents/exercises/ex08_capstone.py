"""Exercise A08: the agent loop, tested against a scripted fake model.

Run: uv run python docs/learn/tracks/agents/exercises/ex08_capstone.py

Responses mimic the Messages API as plain dicts:
    {"stop_reason": "tool_use" | "end_turn" | "max_tokens" | "refusal",
     "content": [{"type": "text", "text": ...},
                 {"type": "tool_use", "id": ..., "name": ..., "input": {...}}]}
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from _check import run, task

Block = dict[str, Any]


class FakeClient:
    """Replays scripted responses and records the messages it was sent."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.seen: list[list[dict[str, Any]]] = []

    def create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        self.seen.append(copy.deepcopy(messages))
        return self.script.pop(0)


def tool_use(id_: str, name: str, **inp: Any) -> Block:
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


def text(t: str) -> Block:
    return {"type": "text", "text": t}


# ------------------------------------------------------------------ your tasks
def run_agent(
    client: FakeClient,
    task_text: str,
    tools: dict[str, Callable[[dict[str, Any]], str]],
    max_steps: int = 8,
) -> tuple[str, list[dict[str, Any]]]:
    """The agent loop. Return (answer, trace).

    - messages starts as [{"role": "user", "content": task_text}];
    - each step: response = client.create(messages=messages, tools=[{"name": n} for n in tools]);
      append {"role": "assistant", "content": response["content"]} unchanged;
    - stop_reason "end_turn": return the concatenated text blocks;
      "max_tokens": return "[cut off at max_tokens]"; "refusal": return "[declined]";
    - "tool_use": run every tool_use block; a tool that raises, or an unknown tool, gives
      {"type": "tool_result", "tool_use_id": id, "content": message, "is_error": True};
      success gives the same without is_error. Append ALL results as ONE user message;
    - trace: one dict per tool call {"tool": name, "ok": bool};
    - after max_steps model calls without finishing, return "[stopped: step limit]"."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
def _tools() -> dict[str, Callable[[dict[str, Any]], str]]:
    def calculator(inp: dict[str, Any]) -> str:
        a, op, b = inp["a"], inp["op"], inp["b"]
        if op == "/" and b == 0:
            raise ZeroDivisionError("division by zero")
        return str({"+": a + b, "*": a * b, "/": a / b}[op])

    def search_notes(inp: dict[str, Any]) -> str:
        return "kelly.md: Kelly fraction f = (p·o − 1)/(o − 1)"

    return {"calculator": calculator, "search_notes": search_notes}


@task("a direct answer")
def _() -> None:
    c = FakeClient([{"stop_reason": "end_turn", "content": [text("Hello!")]}])
    answer, trace = run_agent(c, "hi", _tools())
    assert answer == "Hello!"
    assert trace == []
    assert c.seen[0] == [{"role": "user", "content": "hi"}]


@task("parallel tool calls, results in one message")
def _() -> None:
    first = [
        text("Let me check."),
        tool_use("t1", "search_notes", query="kelly"),
        tool_use("t2", "calculator", a=0.55, op="*", b=2.0),
    ]
    c = FakeClient(
        [
            {"stop_reason": "tool_use", "content": first},
            {"stop_reason": "end_turn", "content": [text("f = 0.1")]},
        ]
    )
    answer, trace = run_agent(c, "Kelly for p=0.55, odds 2?", _tools())
    assert answer == "f = 0.1"
    assert trace == [{"tool": "search_notes", "ok": True}, {"tool": "calculator", "ok": True}]
    sent = c.seen[1]
    assert sent[1] == {"role": "assistant", "content": first}, (
        "append the assistant content unchanged"
    )
    assert len(sent) == 3, "all tool results must go in ONE user message"
    results = sent[2]["content"]
    assert sent[2]["role"] == "user"
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert results[1]["content"] == "1.1"
    assert "is_error" not in results[0]


@task("errors come back as results")
def _() -> None:
    c = FakeClient(
        [
            {
                "stop_reason": "tool_use",
                "content": [
                    tool_use("a", "calculator", a=1, op="/", b=0),
                    tool_use("b", "teleport"),
                ],
            },
            {"stop_reason": "end_turn", "content": [text("Can't divide by zero.")]},
        ]
    )
    answer, trace = run_agent(c, "1/0?", _tools())
    results = c.seen[1][2]["content"]
    assert all(r["is_error"] is True for r in results)
    assert "division by zero" in results[0]["content"]
    assert "teleport" in results[1]["content"]
    assert trace == [{"tool": "calculator", "ok": False}, {"tool": "teleport", "ok": False}]
    assert answer == "Can't divide by zero."


@task("stop reasons and the step limit")
def _() -> None:
    c = FakeClient([{"stop_reason": "max_tokens", "content": [text("The answer is")]}])
    assert run_agent(c, "x", _tools())[0] == "[cut off at max_tokens]"
    c = FakeClient([{"stop_reason": "refusal", "content": []}])
    assert run_agent(c, "x", _tools())[0] == "[declined]"
    loop = {"stop_reason": "tool_use", "content": [tool_use("x", "search_notes", query="q")]}
    c = FakeClient([loop] * 3)
    answer, trace = run_agent(c, "x", _tools(), max_steps=3)
    assert answer == "[stopped: step limit]"
    assert len(trace) == 3
    assert len(c.seen) == 3


run(globals())
