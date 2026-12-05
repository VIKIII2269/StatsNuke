# L13 · Inference: decoding, sampling and the KV cache

> **Goal:** understand how a trained model generates text fast. Cover sampling strategies (greedy, temperature, top-k, top-p), the KV cache and its memory maths, why decoding is limited by memory bandwidth rather than compute, batching, and speculative decoding.

## 1. Decoding strategies

At each step the model gives a distribution p over the vocabulary. How you pick from it changes the output a lot.

- **Greedy:** take the argmax. Deterministic, but prone to repetitive loops and bland text.
- **Temperature T:** sample from softmax(z / T) (L04). T < 1 sharpens, T > 1 flattens.
- **Top-k:** keep only the k most likely tokens, renormalise, then sample. A fixed k is too many when the model is confident and too few when it's unsure.
- **Top-p (nucleus):** keep the smallest set of top tokens whose probabilities sum to at least p (e.g. 0.9), renormalise, sample. The set adapts: it is tiny when the model is sure and wide when it isn't (Holtzman et al., 2019).
- **Min-p:** keep tokens with probability at least m × p_max; it scales with the model's confidence.

Typical settings: T ≈ 0.7–1.0 with top-p ≈ 0.9–0.95 for open-ended text; T ≈ 0 for extraction and code where you want the single most likely answer. Order matters: temperature is usually applied before the truncation.

<!-- viz L13 -->

## 2. Prefill and decode

Generation has two phases:

1. **Prefill:** run the whole prompt through the model in one parallel pass, computing every layer's keys and values for every prompt token. Lots of arithmetic per weight read: it is **compute-bound**, like training.
2. **Decode:** generate one token per step. Each step needs the full model but processes only one new position per sequence: very little arithmetic per weight read, so it is **memory-bandwidth-bound**.

Two latency numbers matter: **time to first token** (prefill) and **time per output token** (decode).

## 3. The KV cache

Attention at step t needs the keys and values of every earlier position. Recomputing them each step would cost O(t) passes over the prefix. Instead, store them: the **KV cache**. Each step computes K and V only for the new token, appends them, and attends over the cache.

Its size:

$$\text{bytes} = 2 \times L \times n_{kv} \times d_{head} \times T \times B \times \text{bytes per element}$$

(2 for K and V, L layers, n_kv key/value heads of size d_head, T tokens, batch B.) For a 7B-class model with 32 layers, 32 KV heads of 128 dimensions, in bf16: 2 · 32 · 32 · 128 · 2 = 524,288 bytes = **0.5 MiB per token**. A 4,096-token context is 2 GiB per sequence, and 32 such sequences need 64 GiB, more than the weights themselves.

That's why **grouped-query attention** (8 KV heads instead of 32 cuts the cache 4×), **multi-query attention** (1 KV head), cache quantisation, and **paged attention** (allocating the cache in blocks like virtual memory, so memory isn't reserved for the maximum length) matter so much in serving.

<!-- viz L13/1 -->

## 4. Why decoding is memory-bound

At batch size 1, each decode step reads every weight once (2N bytes in bf16) and does about 2N FLOPs: about **1 FLOP per byte**. A modern accelerator can do roughly 300+ FLOPs in the time it takes to read one byte from its memory. So the arithmetic units sit mostly idle and

$$\text{tokens/s per sequence} \approx \frac{\text{memory bandwidth}}{\text{bytes of weights (+ KV cache)}}$$

A 7B model in bf16 (14 GB) on a device with 2 TB/s bandwidth: at most ≈ 140 tokens per second per sequence.

Remedies:

- **Batching:** serve many sequences at once. The weights are read once per step and used for every sequence in the batch, so throughput rises almost linearly until compute becomes the limit. **Continuous batching** adds and removes sequences between steps instead of waiting for a whole batch to finish.
- **Quantisation:** fewer bytes per weight means proportionally faster decoding (L14).
- **Speculative decoding** (below).

<!-- viz L13/3 -->

## 5. Speculative decoding

A small, fast **draft model** proposes γ tokens. The big **target model** checks all of them in a *single* forward pass (like a mini prefill, which is cheap because decoding is memory-bound). Tokens are accepted left to right with a rejection-sampling rule that guarantees the output distribution is **exactly** the target model's. At the first rejection the target samples a corrected token, so every check yields at least one token.

If each draft token is accepted with probability α (independently), the expected number of tokens per target pass is

$$\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

With α = 0.8 and γ = 4: (1 − 0.8⁵)/0.2 = 3.36 tokens per pass instead of 1. Variants draft with extra heads on the target model itself (Medusa, EAGLE) or with n-gram lookup from the prompt.

<!-- viz L13/2 -->

## 6. Stopping and constraining

Generation stops at an end-of-sequence token, a stop string or a token limit. **Constrained decoding** masks the logits at each step so only tokens consistent with a grammar or JSON schema can be chosen; this is how "structured outputs" guarantee valid JSON for tool calls (Agents A01).

## Check yourself

1. Probabilities (0.5, 0.2, 0.15, 0.1, 0.05). Which tokens does top-p = 0.8 keep?
   <details><summary>Answer</summary>Cumulative 0.5, 0.7, 0.85: the first three (the set first reaching ≥ 0.8). Renormalised: 0.588, 0.235, 0.176.</details>
2. KV cache for 32 layers, 8 KV heads × 128 dims, bf16, 8,192 tokens, batch 1?
   <details><summary>Answer</summary>2 · 32 · 8 · 128 · 2 bytes = 131,072 bytes per token × 8,192 = 1 GiB.</details>
3. Why does batching raise throughput without slowing each sequence much?
   <details><summary>Answer</summary>Decoding is memory-bound: reading the weights dominates. One read serves every sequence in the batch, so extra sequences add little time until compute becomes the bottleneck.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex13_sampling.py`: implement temperature, top-k and top-p filtering, KV-cache sizing and the speculative-decoding expectation, and check the expectation by simulation.

```bash
uv run python docs/learn/tracks/llm/exercises/ex13_sampling.py
```
