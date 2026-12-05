# L11 · Training at scale: numbers, memory and parallelism

> **Goal:** understand what it physically takes to train a big model: floating-point formats and mixed precision, where the memory goes (≈ 16 bytes per parameter before activations), and how work is split across thousands of accelerators with data, tensor and pipeline parallelism and sharded optimisers.

## 1. Floating-point formats

A float stores a sign, an **exponent** (range) and a **mantissa** (precision):

| Format | Bits (sign/exp/mantissa) | Largest value | Relative precision |
|---|---|---|---|
| fp32 | 1 / 8 / 23 | ≈ 3.4 × 10³⁸ | ≈ 6 × 10⁻⁸ |
| fp16 | 1 / 5 / 10 | 65,504 | ≈ 5 × 10⁻⁴ |
| **bf16** | 1 / 8 / 7 | ≈ 3.4 × 10³⁸ | ≈ 4 × 10⁻³ |
| fp8 (E4M3) | 1 / 4 / 3 | 448 | ≈ 6 × 10⁻² |

**bf16** ("brain float") keeps fp32's 8-bit exponent and so its range, but has only 7 mantissa bits. Deep learning tolerates low precision far better than overflow, so bf16 is the standard training format: no loss scaling is needed. fp16 has more precision but overflows above 65,504, so fp16 training needs **loss scaling** (multiply the loss by a big factor so small gradients don't underflow, then divide it back out).

<!-- viz L11 -->

## 2. Mixed precision

Matrix multiplications run in bf16 (or fp8) on tensor cores, many times faster than fp32. But a **master copy** of the weights is kept in fp32, because an update like 3 × 10⁻⁴ × gradient is far below bf16's resolution near 1.0 (≈ 0.008) and would round away to nothing. Optimiser states also stay in fp32.

## 3. Where training memory goes

For N parameters, mixed-precision Adam:

| Item | Bytes per parameter |
|---|---|
| bf16 weights (used in the forward and backward pass) | 2 |
| bf16 gradients | 2 |
| fp32 master weights | 4 |
| fp32 Adam m | 4 |
| fp32 Adam v | 4 |
| **total model state** | **16** |

So a 7B model needs ≈ 112 GB of model state, more than one 80 GB accelerator, before counting **activations**. Activations scale with batch × sequence × d × layers (roughly 34·T·d bytes per layer per sequence without attention-score storage, more with it) and can exceed the model state. **Activation checkpointing** stores only each block's input and recomputes the rest in the backward pass: about one extra forward pass (≈ 33% more compute) for a large memory saving.

<!-- viz L11/1 -->

## 4. Parallelism: splitting the work

**Data parallelism (DP).** Every device holds a full copy of the model and processes a different slice of the batch. After the backward pass the gradients are averaged with an **all-reduce**. Simple and efficient, but each device must fit the whole model state.

**Sharded data parallelism (ZeRO / FSDP).** Remove the redundancy: shard the optimiser states (ZeRO stage 1), also the gradients (stage 2), also the parameters (stage 3, ≈ FSDP) across the N_d data-parallel devices, gathering parameters just in time for each layer. Per-device model state falls from 16N bytes to about 16N / N_d.

**Tensor parallelism (TP).** Split individual weight matrices across devices: e.g. the MLP up-projection by columns, the down-projection by rows, so each device does part of every matmul. It needs fast interconnect (communication inside every layer), so it is used within a node, typically 8-way.

**Pipeline parallelism (PP).** Put different layers on different devices; activations flow device to device. To avoid devices idling (the **pipeline bubble**), the batch is split into micro-batches that flow through in a staggered way.

**Expert parallelism** places different experts of a mixture-of-experts model on different devices (L14).

Big runs combine them ("3-D parallelism"): for example TP = 8 inside each node, PP = 8 across nodes, and DP across the rest.

<!-- viz L11/2 -->

## 5. Throughput and utilisation

**Model FLOPs utilisation (MFU)** = useful model FLOPs per second ÷ the hardware's peak. Training time ≈ 6·N·D / (devices × peak × MFU). Well-tuned large runs reach roughly 35–55% MFU; the rest goes to communication, memory-bound operations and bubbles.

Worked example: N = 7 × 10⁹, D = 2 × 10¹² tokens → 6ND = 8.4 × 10²² FLOPs. On 1,024 accelerators at 10¹⁵ FLOP/s peak and 40% MFU: 8.4 × 10²² / (1,024 × 4 × 10¹⁴) ≈ 2.05 × 10⁵ s ≈ 2.4 days.

## 6. Keeping a long run alive

- **Checkpoints** of weights and optimiser state every few hours; a run on thousands of devices sees hardware failures regularly.
- **Loss spikes:** clipping, lower learning rates, skipping bad batches, or rolling back to a checkpoint.
- **Determinism and data order:** record the data order so a restart resumes exactly.
- **Data pipeline:** deduplication, quality filtering and a careful mixture of sources matter as much as the architecture.

## Check yourself

1. Why can't you simply keep the weights in bf16 and apply Adam updates there?
   <details><summary>Answer</summary>bf16 has ~3 significant decimal digits; an update much smaller than about 0.4% of a weight rounds to zero, so learning stalls. The fp32 master copy accumulates small updates.</details>
2. A 13B model with mixed-precision Adam: how much memory does the model state need, and per device with ZeRO-3 over 16 devices?
   <details><summary>Answer</summary>16 × 13B = 208 GB; ÷ 16 = 13 GB per device (plus activations and buffers).</details>
3. Which parallelism needs the fastest interconnect, and why?
   <details><summary>Answer</summary>Tensor parallelism: every layer's matmuls are split, so devices must exchange partial results several times per layer, per micro-batch.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex11_memory.py`: round floats to bf16 by bit manipulation, compute training memory with and without ZeRO, and estimate training time from FLOPs and MFU.

```bash
uv run python docs/learn/tracks/llm/exercises/ex11_memory.py
```
