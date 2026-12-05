# A05 · Evaluating agents

> **Goal:** measure agents honestly. Build task suites with checkable outcomes, grade final states and trajectories, use LLM judges carefully, understand pass@k vs pass^k for reliability, and account for the large run-to-run variance of agents.

## 1. Why agent evals are different

A chat model is judged on one response. An agent takes many steps with side effects, may reach the goal by different paths, and is **non-deterministic**: the same task can succeed on one run and fail on the next. So an agent eval needs:

- **tasks with checkable outcomes:** tests pass, the database is in the expected state, the answer matches;
- **many trials per task**, not one;
- attention to **cost and latency**, not just success.

## 2. What to grade

- **Outcome (final state):** did the environment end up right? The gold standard when you can check it automatically: unit tests, a state diff, an exact answer.
- **Trajectory:** did it take reasonable steps: no destructive actions, sensible tool use, no unnecessary loops? Catches agents that reach the goal dangerously or by luck.
- **Process constraints:** did it ask for confirmation before irreversible actions, respect permissions, stay within budget?

Start with a few dozen realistic tasks drawn from real usage, including hard and adversarial ones, and grow the set from observed failures.

## 3. LLM-as-judge

For open-ended outputs (a research report, a reply to a customer), a model can grade against a rubric. Make it reliable:

- give a **specific rubric** with concrete criteria, scored separately;
- ask for reasoning **before** the score;
- **swap the order** in pairwise comparisons to cancel position bias, and watch for length bias (L15);
- **calibrate** against human grades on a sample and report agreement.

<!-- viz A05/1 -->

## 4. pass@k and pass^k

Run each task n times; c runs succeed. Two different questions:

- **pass@k:** can it succeed *at least once* in k tries? Relevant when you can check and pick the good attempt (L15): $1 - \binom{n-c}{k}/\binom{n}{k}$.
- **pass^k:** does it succeed *every time* in k tries? Relevant for agents that act on their own, where every run counts (introduced with the τ-bench benchmark): estimated by $\binom{c}{k}/\binom{n}{k}$, roughly $p^k$ for success rate p.

An agent with 80% per-run success has pass@8 near 100% but pass^8 = 0.8⁸ ≈ 17%. Consistency, not peak ability, is what users feel.

<!-- viz A05 -->

## 5. Variance and sample size

Agent success rates are noisy. On 50 tasks, an observed 70% has a standard error of √(0.7 · 0.3/50) ≈ 6.5 points, so a 5-point difference between two versions is not evidence of anything. Run more tasks, run each several times, compare versions on the **same tasks** (paired), and report intervals (StatsNuke module 07, L15).

## 6. Watching production

Offline evals don't cover everything. In production:

- **trace** every run: prompts, tool calls, results, latency, cost (A07);
- sample traces for **human review**, especially failures and long runs;
- track success signals (task completed, user corrected the agent, user abandoned);
- feed real failures back into the eval suite.

## Check yourself

1. An agent succeeds on 8 of 10 runs of a task. Estimate pass^3 with C(c, k)/C(n, k).
   <details><summary>Answer</summary>C(8,3)/C(10,3) = 56/120 = 0.467.</details>
2. Why grade trajectories and not only outcomes?
   <details><summary>Answer</summary>An agent can reach the right final state through risky or wasteful actions (deleting and recreating data, ignoring permissions, lucky guesses). Trajectory grading catches unsafe or inefficient behaviour the outcome hides.</details>
3. Version A scores 70% and version B 74% on the same 50 tasks, one run each. Is B better?
   <details><summary>Answer</summary>Not established: the standard error is about 6.5 points per version. Run more tasks and trials and use a paired comparison before concluding.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex05_agent_evals.py`: implement pass@k and pass^k estimators, a trajectory grader that flags forbidden actions, and a paired bootstrap comparison of two agent versions.

```bash
uv run python docs/learn/tracks/agents/exercises/ex05_agent_evals.py
```
