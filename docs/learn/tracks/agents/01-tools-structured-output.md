# A01 · Tool use and structured output

> **Goal:** know exactly how tool calling works on the wire, how to describe tools so a model uses them well, how to validate inputs with JSON Schema, how to return errors the model can recover from, and how structured outputs and MCP fit in.

## 1. The protocol

You send the model a list of tools, each with a **name**, a **description** and an **input schema** (JSON Schema). When the model wants a tool it stops with `stop_reason = "tool_use"` and returns one or more `tool_use` blocks:

```json
{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris", "unit": "celsius"}}
```

Your code runs each tool and replies in **one** user message containing a `tool_result` per call, matched by id:

```json
{"type": "tool_result", "tool_use_id": "toolu_01", "content": "18°C, light rain"}
```

Rules that trip people up:

- Append the assistant's content **unchanged** (thinking and tool_use blocks included) before your results.
- Every `tool_use` needs a matching `tool_result`, even when you refuse to run it.
- The model may request **several tools in parallel** in one turn; return all the results together.

## 2. Writing tools a model can use

A tool description is a prompt. The model only knows what you tell it.

- **Say what it does, when to use it, and when not to.** "Search the internal wiki for policy documents. Use for questions about company rules; not for code."
- **Name parameters clearly** and describe units and formats ("date: ISO 8601, e.g. 2026-03-01").
- **Use enums** for closed sets of values; give defaults.
- **Make tools task-shaped**, not API-shaped: one `schedule_meeting` beats five low-level calendar calls the model must chain correctly.
- **Return concise, relevant results** with identifiers the model can use in the next call; truncate huge outputs and say so.
- **Keep the tool set small** and non-overlapping. Many similar tools confuse selection.

## 3. Validate everything

The model's input is untrusted data. Validate against the schema before acting:

- required fields present, types right, enums respected, numbers in range;
- no unexpected fields (`additionalProperties: false`) for anything risky;
- semantic checks your schema can't express (the file is inside the sandbox; the amount is under the limit).

<!-- viz A01 -->

## 4. Errors are results, not crashes

When a call fails (bad input, not found, timeout), return a `tool_result` with `is_error: true` and a message that helps the model fix it:

- bad: `Error 400`;
- good: `unit must be "celsius" or "fahrenheit"; got "kelvin"`.

Models are good at reading an error, correcting the call and retrying. A crash ends the run; an informative error usually costs one extra step.

## 5. Structured outputs

Sometimes you don't need a tool at all, just a machine-readable answer. Options:

- **Ask for JSON** in the prompt and parse it, with retries on failure;
- **Constrained decoding** (structured outputs): the API restricts sampling so the output always matches your schema (L13);
- **A "tool" as an output format:** define a tool whose schema is the answer shape and require the model to call it.

Guaranteed-valid syntax doesn't mean correct *content*: still validate values and business rules.

## 6. MCP: tools as a standard

The **Model Context Protocol** is an open standard for connecting models to tools and data. An MCP **server** exposes tools (actions), resources (readable data) and prompts; any MCP-capable **client** (a chat app, an IDE, your agent) can discover and use them. It separates *building* integrations from *using* them: write a server for your database once, use it from every client. The same design rules apply: clear descriptions, validated inputs and least privilege (A06).

## Check yourself

1. The model requests three tools in one turn. How do you send the results back?
   <details><summary>Answer</summary>In a single user message with three tool_result blocks, each carrying the matching tool_use_id.</details>
2. A tool receives `{"days": -3}` where days must be 1–14. What should it return?
   <details><summary>Answer</summary>A tool_result with is_error: true and a helpful message such as "days must be between 1 and 14; got -3", not an exception that crashes the loop.</details>
3. Why is "task-shaped" better than "API-shaped" tool design?
   <details><summary>Answer</summary>Fewer, higher-level tools mean fewer steps and fewer chances to chain low-level calls wrongly; the tool encodes the correct sequence once in code.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex01_tool_validation.py`: write a small JSON Schema validator (types, required, enums, ranges, extra fields) and a dispatcher that turns every failure into a helpful `is_error` result.

```bash
uv run python docs/learn/tracks/agents/exercises/ex01_tool_validation.py
```
