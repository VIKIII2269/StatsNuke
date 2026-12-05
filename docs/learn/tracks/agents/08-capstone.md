# A08 · Capstone: build a general tool-using agent

> **Goal:** put the track together. Build a small research agent with real tools (search over notes with BM25, a calculator, reading files inside a sandbox, saving a note), a manual agent loop with step limits and error handling, guardrails, a trace and a cost estimate. Run it offline against a scripted model, then live against the Claude API.

## 1. The design

```
user task ──► loop ──► model (Claude, or a scripted fake offline)
               ▲  │
               │  └─► tool calls ─► validate (A01) ─► policy (A06) ─► run ─► result / is_error
               └────────────── tool_result blocks, all in one user message
trace: every step's tool, input, ok/error, tokens (A07)
```

Tools (all local and safe):

| Tool | Does | Guardrail |
|---|---|---|
| `search_notes(query, k)` | BM25 over a folder of notes (L16) | read-only |
| `read_note(name)` | returns one note's text | only files inside the notes folder |
| `calculator(expression)` | arithmetic | parses numbers and operators only, never `eval` of code |
| `save_note(name, text)` | writes a note | asks for approval unless auto-approve is set |

## 2. The loop, line by line

The loop is the one from A00 and Track S module 20, with production habits added:

```python
def run_agent(client, task, tools, max_steps=10):
    messages = [{"role": "user", "content": task}]
    for step in range(max_steps):
        response = client.create(messages=messages, tools=specs(tools))
        messages.append({"role": "assistant", "content": response.content})  # unchanged
        if response.stop_reason != "tool_use":
            return final_text(response), trace
        results = []
        for call in tool_uses(response):
            content, is_error = dispatch(call.name, call.input)  # validate + policy + run
            results.append(tool_result(call.id, content, is_error))
        messages.append({"role": "user", "content": results})  # all results together
    return "[stopped: step limit]", trace
```

Key details:

- **Append the assistant content unchanged**, including thinking blocks, before the results.
- **All tool results go in one user message**, one block per `tool_use` id.
- **Check `stop_reason`:** `end_turn` (done), `tool_use` (continue), `max_tokens` (the answer was cut off), `refusal` (declined).
- **Cap the steps**, and return a clear message when the cap is hit.

## 3. Going live with the Claude API

The live client wraps the Anthropic Python SDK. The pattern matches the FPL agent in `docs/learn/agent/fpl_agent.py`:

```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system=SYSTEM,
    tools=tool_specs,
    messages=messages,
    output_config={"effort": "medium"},
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",  # on a policy decline, retry on a suitable fallback model
)
```

Run the reference agent:

```bash
# offline: a scripted model shows the full loop without an API key
uv run python docs/learn/tracks/agents/research_agent.py --offline

# live
export ANTHROPIC_API_KEY=...
uv run --with anthropic python docs/learn/tracks/agents/research_agent.py "What is the Kelly fraction for p=0.55 at odds 2.0, and which note explains it?"
```

For production, the SDK's **Tool Runner** (`client.beta.messages.tool_runner`) drives this loop for you; write it by hand once so you know what it does.

<!-- viz A08 -->

## 4. Extensions (pick two)

1. **Compaction (A02):** when the transcript passes a token budget, summarise older turns.
2. **Evals (A05):** write 10 tasks with checkable answers, run each 5 times, report pass@1 and pass^5.
3. **Parallel subagents (A04):** split a question into sub-questions and run workers concurrently.
4. **Retries (A07):** wrap the client with backoff and jitter, and log retries in the trace.
5. **Injection test (A06):** add a note containing an injected instruction and show your guardrails stop it.
6. **MCP (A01):** expose the tools as an MCP server and use them from an MCP client.

## 5. What "done" looks like

- The offline run completes, shows tool calls and a final answer, and stays within the step limit.
- Invalid tool input comes back as a helpful error, never a crash.
- `save_note` can't run without approval (or explicit auto-approve), and `read_note` can't escape the notes folder.
- Each run produces a trace with tool calls, errors and an estimated cost.
- You can explain every line of the loop and every guardrail.

## Practical

`docs/learn/tracks/agents/exercises/ex08_capstone.py`: implement the agent loop against a scripted fake client, with step limits, `stop_reason` handling, parallel tool results in one message, error results and a trace. The checks replay several scripted conversations.

```bash
uv run python docs/learn/tracks/agents/exercises/ex08_capstone.py
```
