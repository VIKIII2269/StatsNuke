# L14 · Efficiency: quantisation, LoRA, FlashAttention and mixture of experts

> **Goal:** know the four techniques that make big models cheap enough to run and adapt: quantising weights to 8 or 4 bits, fine-tuning with low-rank adapters (LoRA), computing attention without materialising the T × T matrix (FlashAttention), and activating only part of the network per token (mixture of experts).

## 1. Quantisation: fewer bits per weight

Decoding speed and memory are set by bytes of weights (L13). Storing weights in 8 or 4 bits instead of 16 halves or quarters both.

**Absmax (symmetric) quantisation** to b bits: with $q_{\max} = 2^{b-1} - 1$ (127 for int8),

$$s = \frac{\max_i |w_i|}{q_{\max}},\qquad q_i = \text{round}(w_i / s),\qquad \hat w_i = s\,q_i$$

The error per weight is at most s/2. **Asymmetric (zero-point)** quantisation maps [min, max] onto [0, 2^b − 1] with a scale and an integer offset, using the range better when values are skewed.

**The outlier problem.** One large weight sets s for everyone, so every other weight gets coarse steps. Fixes:

- **group-wise scales:** one scale per block of 32–128 weights, so an outlier only hurts its own group (the scales cost a little extra memory);
- **outlier-aware methods:** keep the few outlier features in 16 bits (LLM.int8()), or rotate or rescale weights and activations to spread outliers out (SmoothQuant, rotation methods);
- **error-compensating methods:** GPTQ and AWQ choose rounding using a small calibration set, so the *layer outputs* stay close, not just the weights.

8-bit weights are nearly lossless; 4-bit with group-wise scales loses a little quality and is the common way to run big models on small hardware. Quantising activations and the KV cache too (fp8/int8) speeds up compute-bound prefill.

<!-- viz L14 -->

## 2. LoRA: fine-tune a tiny fraction of the parameters

Full fine-tuning updates all N weights and needs full optimiser state (16 bytes per parameter, L11). **LoRA** (Hu et al., 2021) freezes the pretrained W (d × k) and learns a low-rank update:

$$W' = W + \frac{\alpha}{r} BA,\qquad B \in \mathbb{R}^{d\times r},\; A \in \mathbb{R}^{r\times k},\; r \ll d, k$$

- Trainable parameters per matrix: r(d + k) instead of dk. For d = k = 4,096 and r = 16: 131,072 instead of 16.8 million, under 1%.
- B starts at zero, so W′ = W at the start: training begins exactly from the pretrained model.
- After training, BA can be **merged** into W: no extra inference cost. Or keep many small adapters and swap them per task or customer.
- **QLoRA** keeps the frozen base in 4 bits and trains LoRA adapters on top, so a large model can be fine-tuned on one GPU.

Why low rank works: fine-tuning changes appear to live in a low-dimensional subspace; the pretrained model already has the features, and fine-tuning mostly re-weights them.

<!-- viz L14/1 -->

## 3. FlashAttention: exact attention, less memory traffic

Standard attention writes the T × T score matrix to accelerator memory, reads it back for softmax, writes the weights, and reads them again to multiply by V. For long T that memory traffic dominates. **FlashAttention** (Dao et al., 2022) splits Q, K, V into tiles that fit in fast on-chip memory and computes the output tile by tile, never storing the full matrix.

The trick that makes this possible is the **online softmax**: keep a running maximum m and running sum ℓ per query. When a new tile of scores x arrives:

$$m' = \max(m, \max x),\qquad \ell' = \ell\,e^{m-m'} + \sum e^{x-m'}$$

and rescale the partial output by the same factor e^(m − m′). The result is *exactly* standard attention, not an approximation, with memory linear in T and several times faster in practice. It is why long contexts became affordable.

<!-- viz L14/3 -->

## 4. Mixture of experts: big model, small cost per token

In a **mixture-of-experts (MoE)** layer, the single MLP is replaced by E expert MLPs plus a small **router**. For each token the router computes a score per expert (a softmax over x·W_r), picks the top k (often 2 of 8, or 8 of 128+), and the output is the score-weighted sum of those k experts.

- **Total parameters** grow with E (knowledge capacity); **active parameters** per token grow only with k (compute cost). A model can have hundreds of billions of parameters but the per-token FLOPs of a much smaller dense model.
- **Load balancing:** if the router sends most tokens to a few experts, the rest are wasted and those few are overloaded. Training adds an auxiliary loss that rewards even usage (for example E · Σᵢ fᵢ Pᵢ, where fᵢ is the fraction of tokens routed to expert i and Pᵢ its mean router probability), and experts have a **capacity**; tokens beyond it are dropped or rerouted.
- **Cost:** all experts must sit in memory, and in serving the experts are spread over devices (expert parallelism), with tokens shuffled between them.

<!-- viz L14/2 -->

## 5. Distillation and pruning, briefly

- **Distillation:** train a small student to match a large teacher's output distributions (minimising KL to the teacher's soft probabilities), which carries more information than hard labels. Many small models are distilled.
- **Pruning:** remove weights, heads or whole layers that contribute little, then fine-tune briefly to recover. Structured pruning (whole units) gives real speedups; unstructured sparsity needs special hardware support.

## Check yourself

1. int8 absmax quantisation of w = (0.5, −1.27, 0.02). What are s and the quantised values?
   <details><summary>Answer</summary>s = 1.27/127 = 0.01; q = round(50, −127, 2) = (50, −127, 2); dequantised exactly (0.5, −1.27, 0.02).</details>
2. LoRA with r = 8 on a 4,096 × 11,008 matrix: how many trainable parameters?
   <details><summary>Answer</summary>8 × (4,096 + 11,008) = 120,832.</details>
3. An MoE model has 8 experts of 7B-sized MLPs, top-2 routing. Why is it cheaper to run per token than a dense model with the same total parameters?
   <details><summary>Answer</summary>Each token passes through only 2 of the 8 experts, so its MLP FLOPs are about 2/8 of the total expert parameters. All of them must still be stored, though.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex14_quant_lora.py`: implement absmax and group-wise int8 quantisation and measure their errors with an outlier, merge a LoRA update, and verify the online softmax against the ordinary one.

```bash
uv run python docs/learn/tracks/llm/exercises/ex14_quant_lora.py
```
