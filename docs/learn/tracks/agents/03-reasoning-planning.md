# A03 · Reasoning and planning

> **Goal:** understand how agents think before and between actions (chain of thought, extended thinking), the main planning patterns (ReAct, plan-and-execute, reflection), and the arithmetic of reliability: why errors compound over long tasks and how verification and retries fight back.

## 1. Thinking before answering

Models do better on hard problems when they reason in steps before committing: **chain of thought**. Modern models can do this as **extended thinking**, a reasoning phase whose content is separate from the final answer, with a budget you can set (more thinking, more accuracy on hard tasks, more latency and cost). Models trained with reinforcement learning on verifiable tasks (L15) learn to plan, check intermediate results and backtrack inside this phase.

In an agent, thinking also happens **between tool calls**: interpreting a result, deciding whether it answered the question, choosing the next action. This "interleaved" reasoning is where most agent intelligence lives.

## 2. Planning patterns

- **ReAct (reason + act):** alternate a thought, an action and an observation, one step at a time. Flexible and adaptive: every observation can change the plan. The default shape of tool-using agents.
- **Plan-and-execute:** first write a full plan (often a checklist), then execute it step by step, revising the plan when something surprising happens. Better for long tasks: the plan keeps the agent oriented, and a written to-do list survives context compaction (A02).
- **Reflection / self-critique:** after producing a result, critique it against the goal (or have a second model or prompt do so) and revise. Works best with concrete criteria: tests, a rubric, a checklist.
- **Search over alternatives:** sample several candidate solutions and pick the best by a verifier (tests, a reward model, majority vote). Spending more inference compute this way is a reliable way to buy accuracy when a good verifier exists.

## 3. Error compounding

If each step succeeds independently with probability p, a task of n steps succeeds with probability

$$P(\text{success}) = p^n$$

| p per step | 10 steps | 30 steps | 100 steps |
|---|---|---|---|
| 0.99 | 0.90 | 0.74 | 0.37 |
| 0.95 | 0.60 | 0.21 | 0.006 |
| 0.90 | 0.35 | 0.04 | 0.00003 |

Long-horizon tasks demand very high per-step reliability, or a way to **catch and fix** errors.

<!-- viz A03 -->

## 4. Verification turns errors into retries

Suppose a checker catches a failed step with probability r (its recall), and a caught failure can be retried up to m times. A step then fails only if every attempt fails *and* the last failure goes undetected, or the retries run out. With per-attempt failure q = 1 − p and detection r, the probability that a single attempt leads to an *undetected* failure is q(1 − r), and with up to m retries the step's success probability is

$$p_{\text{step}} = 1 - q(1-r)\sum_{i=0}^{m}(qr)^{i} - (qr)^{m+1}$$

The details matter less than the lesson: **good verification is the strongest lever on long-task reliability**. Tests for code, schema checks for data, re-reading the requirements before declaring done, and environment feedback (did the page load?) all raise r.

## 5. Practical habits that help agents plan

- Ask for a **plan and success criteria** up front for long tasks; keep it in a file.
- **Check before acting** on anything irreversible; check after acting on everything.
- Prefer **small, verifiable steps** to big leaps.
- When stuck, **step back**: re-read the goal, list hypotheses, gather evidence, instead of retrying the same thing.
- **Stop when done:** define done as criteria met and verified, not "I think it's fine".

## 6. Thinking budgets in practice

More reasoning helps on hard, multi-step problems (maths, debugging, planning), and is wasted on simple lookups. Adaptive settings let the model decide how much to think; explicit "effort" or budget controls trade quality for latency and cost. Measure on your own tasks (A05) rather than assuming more is always better.

## Check yourself

1. Each step of a 30-step task is 97% reliable. What's the chance the whole task succeeds?
   <details><summary>Answer</summary>0.97³⁰ ≈ 0.401.</details>
2. Why does plan-and-execute help on long tasks compared with pure ReAct?
   <details><summary>Answer</summary>A written plan keeps the agent oriented over many steps, makes progress checkable, and survives context compaction; pure ReAct can drift or forget parts of the goal.</details>
3. A step fails 10% of the time; a checker catches 90% of failures and allows one retry. Roughly how reliable is the step now?
   <details><summary>Answer</summary>Undetected failures happen with probability 0.1 × 0.1 = 0.01 on the first attempt; caught failures (0.09) get one retry, which fails undetected or again with probability 0.1, so total failure ≈ 0.01 + 0.09 × 0.1 = 0.019, about 98% reliable instead of 90%.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex03_reliability.py`: compute compounded success, model verification with retries both by formula and by simulation, and find the per-step reliability a task length requires.

```bash
uv run python docs/learn/tracks/agents/exercises/ex03_reliability.py
```
