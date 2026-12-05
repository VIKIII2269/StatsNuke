# A07 · Production engineering for agents

> **Goal:** run agents reliably and affordably: retries with backoff and jitter, timeouts, idempotency for side effects, rate limits, streaming, tracing and observability, cost accounting and fallbacks.

## 1. Everything fails sometimes

An agent run makes many network calls to the model API and to tools. Each can time out, hit a rate limit (HTTP 429), or fail transiently (5xx). With 50 calls at 99% success each, a run without retries fails 40% of the time (A03). Production agents need the same reliability engineering as any distributed system.

## 2. Retries with exponential backoff and jitter

Retry **transient** errors (timeouts, 429, 5xx, dropped connections); don't retry permanent ones (400 bad request, 401, 404) because they won't fix themselves.

$$\text{wait}_n = \min(\text{cap},\; \text{base}\cdot 2^{n-1}) + \text{jitter}$$

- **Exponential:** give an overloaded service time to recover.
- **Jitter:** randomise waits so thousands of clients don't retry in synchronised waves (StatsNuke module 18 has a lab on this).
- **Respect Retry-After** headers when the server sends them.
- **Cap the attempts** and the total time.

<!-- viz A07 -->

## 3. Timeouts

Every call needs a timeout, or one hung request hangs the whole agent. Set timeouts per operation type (a model call that streams a long answer needs longer than a database lookup), plus an overall deadline for the run. Streaming lets you detect a stalled response early (no tokens for N seconds) instead of waiting for a full timeout.

## 4. Idempotency: safe retries for side effects

A retried "send payment" after a timeout might pay twice, because the first attempt may have succeeded and only the response was lost. Make side-effecting operations **idempotent**:

- attach an **idempotency key** (a unique id per logical operation); the server stores the result of the first request with that key and returns it for repeats;
- or design operations as "set state to X" rather than "add Y";
- record what the agent has already done in durable state, so a restarted run doesn't redo it.

## 5. Rate limits and concurrency

APIs limit requests and tokens per minute. Use a client-side limiter (token bucket), queue work, and size concurrency to stay under the limits. With parallel subagents (A04) the limit is shared: one runaway worker can starve the others.

## 6. Observability: traces

Log each run as a **trace**: a tree of spans for every model call and tool call, with inputs, outputs, token counts, latency, cost, errors and retries. Traces answer: Why did this run fail? Where does the time go? Which tool is slow or flaky? What does a typical run cost?

Redact secrets and personal data in logs. Keep enough to replay a run for debugging.

<!-- viz A07/1 -->

## 7. Cost control

Cost per run ≈ Σ over model calls of (input tokens × input price + output tokens × output price), minus caching savings (A02), plus tool costs.

- Cache stable prefixes; keep contexts lean.
- Route easy subtasks to smaller, cheaper models and hard ones to stronger models.
- Cap steps and tokens per run; alert on outliers.
- Measure cost per **successful** task, not per call: a cheap agent that fails half the time may cost more overall.

## 8. Fallbacks and graceful degradation

- If the primary model is overloaded or declines, fall back to another model or a simpler path.
- If a tool is down, tell the model (as an error result) so it can choose another approach or report the limitation.
- Always return *something* useful: partial results with a clear statement of what wasn't done beats a silent failure.

## Check yourself

1. Base 1 s, cap 30 s, no jitter: what is the wait before retry attempt 6?
   <details><summary>Answer</summary>min(30, 2⁵) = min(30, 32) = 30 s.</details>
2. Why is retrying a payment request dangerous without idempotency?
   <details><summary>Answer</summary>The first request may have succeeded with only the response lost; a retry would charge twice. An idempotency key makes the server return the original result instead.</details>
3. An agent averages 12 calls of 20k input and 1k output tokens. Input costs 3 and output 15 (per million tokens). What does a run cost?
   <details><summary>Answer</summary>Input 240k × 3/10⁶ = 0.72; output 12k × 15/10⁶ = 0.18; total 0.90 (in the price's currency units), before caching.</details>

## Practical

`docs/learn/tracks/agents/exercises/ex07_reliability_engineering.py`: implement retry with backoff and jitter (with an injectable clock), an idempotency store, a token-bucket rate limiter and a cost calculator for traces.

```bash
uv run python docs/learn/tracks/agents/exercises/ex07_reliability_engineering.py
```
