# A02 · Context engineering and memory

> **Goal:** treat the context window as the agent's scarce working memory. Know what fills it, how it grows over a long task, how to compact it, how to give agents memory beyond it (files, notes, retrieval), and how prompt caching changes the economics.

## 1. Context is working memory

Every model call sees only what's in its context: the system prompt, tool definitions, the conversation so far (including every tool result) and anything retrieved. The model has no other memory of the task. So the central question of agent design is: **what should be in the context at this step?**

Too little and the agent lacks facts; too much and the important parts get diluted. Models use information placed in the middle of a long context less reliably than information at the start or end, and every token costs money and latency. **Context engineering** is choosing, ordering and pruning what goes in.

## 2. How context grows

A long agent run appends at every step:

- the model's reasoning and tool calls;
- tool results, often the biggest part (file contents, search results, logs).

After 50 steps that may be hundreds of thousands of tokens, most of it stale: a file read 40 steps ago, a failed attempt already fixed.

<!-- viz A02 -->

## 3. Keeping it lean

- **Return less from tools:** summaries, the relevant lines, paginated results with a "more available" note (A01).
- **Clear old tool results:** once acted on, replace a bulky result with a short placeholder ("[file read earlier: 400 lines, see notes]").
- **Compaction:** when the context passes a threshold, ask the model to summarise the history so far (goals, decisions, current state, open problems) and continue from the summary. Good summaries keep decisions and unresolved issues and drop raw outputs.
- **Subagents:** delegate a self-contained subtask to a fresh agent with a clean context; only its condensed result comes back (A04).

## 4. Memory beyond the window

- **Scratchpads and files:** let the agent write notes, plans and to-do lists to files and re-read them. Simple and inspectable, and it survives compaction and even restarts.
- **Structured state:** keep task progress in your harness (a list of completed steps, a JSON state) and show the model the current state each turn, rather than relying on it to remember.
- **Retrieval memory:** store past interactions or documents and retrieve the relevant ones (L16). Useful across sessions: user preferences, past solutions.
- **Project instructions:** a standing file of conventions and facts loaded at the start of each session (many coding agents read such a file automatically).

Memory is also an attack surface and a privacy question: an agent that remembers can be poisoned by what it stored (A06), and users should be able to see and delete it.

## 5. Prompt caching economics

Agent calls repeat the same long prefix (system prompt, tools, history) every step. **Prompt caching** stores the processed prefix so later calls reuse it. With Claude, for example, reading from the cache costs about **10%** of the normal input price, while writing to it costs a bit more than normal input (about 1.25× for a 5-minute cache). Rules:

- the cached part must be an **identical prefix**: put stable content (system prompt, tools, documents) first and changing content last;
- editing anything early in the prompt invalidates everything after it;
- caches expire after a short time without use.

For an agent with a large stable prefix, caching can cut input cost several-fold and also reduces time to first token.

<!-- viz A02/1 -->

## 6. The system prompt

The system prompt sets the agent's role, goals, constraints and working style. Good ones:

- state the goal and what "done" looks like;
- explain *why* behind rules, so the model generalises them sensibly;
- describe the tools' roles in the workflow, and when to ask the user;
- avoid contradicting the tool descriptions;
- stay stable across turns so it caches.

## Check yourself

1. Why does an agent's context grow faster than a chat's?
   <details><summary>Answer</summary>Every step appends tool calls and tool results, which are often large (file contents, search results), on top of the model's own messages.</details>
2. A 50k-token stable prefix is reused for 40 calls. Cache writes cost 1.25×, reads 0.1× the base input price. What fraction of the uncached input cost do you pay for that prefix?
   <details><summary>Answer</summary>(1.25 + 39 × 0.1)/40 = 5.15/40 ≈ 0.129, about 13%.</details>
3. Give two ways to keep a long run's context small without losing important decisions.
   <details><summary>Answer</summary>Any two of: compaction into a summary of decisions and state; clearing old tool results; writing notes or state to files and re-reading them; delegating to subagents; returning concise tool outputs.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex02_context.py`: count tokens approximately, implement a compaction policy that keeps the system prompt, recent turns and a summary under a budget, clear stale tool results, and compute prompt-caching costs.

```bash
uv run python docs/learn/tracks/agents/exercises/ex02_context.py
```
