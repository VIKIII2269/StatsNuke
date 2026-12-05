# A00 · What an agent is (and when not to build one)

> **Goal:** a precise picture of an LLM agent: a model, tools, a loop and an environment. Know the difference between a fixed workflow and an autonomous agent, the common patterns between the two, and how to decide which one a problem needs.

## 1. The definition

An **agent** is an LLM that decides, step by step, which actions to take to reach a goal, observes the results, and continues until it judges the task done. Four parts:

1. **Model:** decides what to do next, given everything in its context.
2. **Tools:** functions it can request: search, read a file, run code, call an API (A01).
3. **Loop:** your code sends the conversation to the model, runs any requested tools, appends the results and calls the model again.
4. **Environment:** the world the tools touch (files, a database, a browser, a codebase), which gives feedback the model can check its progress against.

The model never executes anything itself. It **writes a request**; your harness decides whether and how to run it. That separation is the foundation of agent safety (A06).

## 2. The loop

```python
messages = [{"role": "user", "content": task}]
while True:
    response = model(messages, tools)  # think, maybe request tools
    messages.append(assistant(response))  # keep the whole turn
    if response.stop_reason != "tool_use":  # the model is done (or stuck)
        return final_text(response)
    results = [run(call) for call in tool_calls(response)]
    messages.append(user(results))  # observations go back in
```

The **observe → think → act** cycle repeats. The conversation (the *context*) is the agent's working memory: everything it knows about the task so far is in it (A02).

<!-- viz A00 -->

## 3. Workflows vs agents

Not every LLM system should be an agent. Anthropic's "Building effective agents" (2024) distinguishes:

- **Workflows:** LLM calls orchestrated through **predefined code paths**. You decide the steps; the model fills them in.
- **Agents:** the model **dynamically directs** its own process and tool use.

Common workflow patterns, from simplest:

| Pattern | Shape | Use when |
|---|---|---|
| Single call + retrieval | one well-prompted call | most tasks: try this first |
| Prompt chaining | step 1 → check → step 2 → … | a task splits cleanly into fixed stages |
| Routing | classify, then send to a specialised prompt | inputs fall into distinct categories |
| Parallelisation | several calls at once, then combine | independent subtasks, or voting for reliability |
| Orchestrator–workers | an LLM splits the task and delegates | subtasks can't be known in advance |
| Evaluator–optimiser | generate → critique → revise loop | clear criteria and iterative improvement pays |
| **Agent** | open-ended loop with tools | many steps, unpredictable path, verifiable progress |

## 4. When an agent is worth it

Agents trade **cost, latency and predictability** for **flexibility**. Use one when:

- the number and order of steps can't be known in advance (debugging, research, multi-file code changes);
- the environment gives **feedback** the model can use to check itself: tests pass, a page loads, a query returns rows;
- mistakes are **recoverable** or caught before they matter;
- the value of the task justifies many model calls.

Prefer a workflow (or a single call) when the steps are fixed, latency matters, or errors are costly and hard to detect. A good rule: **start with the simplest thing that works and add autonomy only when it measurably helps.**

## 5. The autonomy spectrum

Autonomy is a dial, not a switch:

1. the model answers; a human acts;
2. the model proposes an action; a human approves each one;
3. the model acts within a sandbox; a human reviews the result;
4. the model acts in the real world within limits, with monitoring.

Each step up needs better evaluation (A05) and better guardrails (A06). Many production systems sit at level 2 or 3 for consequential actions.

<!-- viz A00/1 -->

## 6. What makes agents fail

- **Error compounding:** a 95%-reliable step repeated 20 times succeeds end to end only 0.95²⁰ ≈ 36% of the time (A03).
- **Context problems:** the right information isn't in the context, or is buried under noise (A02).
- **Bad tools:** vague descriptions, confusing parameters, unhelpful errors (A01).
- **No stopping rule:** loops that never end, or end too early. Always cap steps and cost.
- **Untrusted input:** instructions hidden in web pages or files hijack the agent (A06).

## Check yourself

1. Who executes a tool call, the model or your code?
   <details><summary>Answer</summary>Your code. The model only emits a structured request; the harness validates it, runs it (or refuses), and returns the result.</details>
2. A support bot classifies each email into one of five categories and drafts a reply from a category-specific template. Workflow or agent?
   <details><summary>Answer</summary>A workflow (routing): the steps are fixed and known in advance.</details>
3. Give two reasons to prefer a workflow over an agent.
   <details><summary>Answer</summary>Any two of: predictable cost and latency; easier to test and debug; fixed steps are known in advance; errors are expensive or hard to detect.</details>

## Practical

There's no coding practical for this introduction. Play with the loop animation above, then take the quiz. Track S module 19 builds a first agent loop step by step.
