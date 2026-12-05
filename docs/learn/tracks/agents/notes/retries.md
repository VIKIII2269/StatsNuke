# Retries

Retry only transient errors (timeouts, 429, 5xx) with exponential backoff plus random jitter, cap
the attempts, and make side effects idempotent with an idempotency key so a retry can't do the
same thing twice (Agents track A07).
