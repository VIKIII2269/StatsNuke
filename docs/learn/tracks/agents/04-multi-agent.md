# A04 · Multi-agent systems

> **Goal:** know when splitting work across several agents helps, the main architectures (orchestrator–workers, pipelines, handoffs, debate), how to reason about their latency and cost, and the failure modes they add.

## 1. Why more than one agent?

A single agent has one context window and works sequentially. Several agents can:

- **parallelise** independent subtasks (research ten companies at once);
- keep **contexts clean**: each worker sees only its subtask, and only a condensed result returns to the coordinator (A02);
- **specialise**: different prompts, tools and even models for different roles (a cheap model for searching, a strong one for synthesis).

The costs: more tokens in total, coordination overhead, and new ways to fail. Anthropic reported that its multi-agent research system used roughly 15× the tokens of an ordinary chat, worthwhile for broad, valuable research questions and wasteful for simple ones.

## 2. Architectures

- **Orchestrator–workers:** a lead agent plans, spawns workers with clear instructions, gathers their results and synthesises. The most common and the most flexible.
- **Pipeline:** fixed stages (research → draft → review), each an agent or a call. Predictable; it is a workflow with agentic stages.
- **Handoffs:** an agent transfers control and context to another (triage → billing specialist). Common in customer-facing systems.
- **Debate / ensemble:** several agents answer independently, then critique or vote. Improves reliability when errors are independent.

## 3. Latency and cost arithmetic

If a task has n subtasks of duration t each:

- sequential: n · t;
- fully parallel workers: t + coordination overhead, as long as the subtasks are independent;
- with dependencies, the floor is the **critical path**: the longest chain of tasks that must run in order.

Cost is roughly the *sum* of all agents' tokens, plus the orchestrator re-reading results. Parallelism buys wall-clock time, not cheaper compute.

<!-- viz A04 -->

## 4. Writing good delegation

Workers start with nothing but what the orchestrator gives them. A good task description says:

- the **objective** and why it matters;
- the **output format** expected back (concise, structured, with sources);
- the **boundaries**: what's in scope, which tools to use, when to stop;
- how much effort is appropriate (a quick check vs a deep investigation).

Vague delegation ("research X") produces duplicated work, gaps and bloated reports. Ask workers to return conclusions plus evidence, not raw transcripts.

## 5. Failure modes

- **Duplication and gaps:** workers overlap or miss parts because the split was unclear.
- **Telephone game:** details lost or distorted as results are summarised up the chain.
- **Error amplification:** one worker's wrong claim becomes the orchestrator's confident conclusion. Ask for sources, cross-check important facts.
- **Runaway cost:** agents spawning agents. Cap depth, count and budget.
- **Coordination of side effects:** two agents editing the same file or resource. Give each worker its own workspace, or serialise writes.

## 6. When to stay single-agent

Tasks that are tightly coupled (each step depends on the last, like most coding changes), need one consistent view of state, or are small, are usually better with one capable agent, possibly using a subagent for an isolated side task. Use multi-agent setups for breadth (many independent directions), not depth.

## Check yourself

1. Six independent subtasks take 4 minutes each; coordination costs 2 minutes. Sequential vs fully parallel wall-clock time?
   <details><summary>Answer</summary>Sequential 24 minutes; parallel 4 + 2 = 6 minutes.</details>
2. Does running workers in parallel reduce total token cost?
   <details><summary>Answer</summary>No. Total tokens are roughly the sum over agents (usually more than one agent would use, because of coordination); parallelism reduces wall-clock time.</details>
3. Name two things a delegation message to a worker should include.
   <details><summary>Answer</summary>Any two of: objective, output format, scope/boundaries and tools, stopping criteria or effort level.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex04_orchestration.py`: compute the critical path and makespan of a task graph with a limited number of workers, and total token cost, then compare sequential and parallel plans.

```bash
uv run python docs/learn/tracks/agents/exercises/ex04_orchestration.py
```
