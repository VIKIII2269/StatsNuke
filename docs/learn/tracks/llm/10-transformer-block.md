# L10 · The transformer block

> **Goal:** assemble the full decoder-only transformer: the residual stream, pre-norm blocks with LayerNorm or RMSNorm, attention and MLP sub-layers, and the final unembedding. Learn to count its parameters, FLOPs and memory from a config, the arithmetic behind every model card.

## 1. The architecture in one picture

```
tokens → embedding (+ position)  ─┐  x: (T, d)
                                  ▼
          ┌──────── block × L ─────────────────┐
          │ x = x + Attention(Norm(x))         │  mix information across positions
          │ x = x + MLP(Norm(x))               │  process each position
          └────────────────────────────────────┘
                                  ▼
               Norm → x Wᵤ (d × V) → logits (T, V)
```

That's all of a GPT-style model. Modern variants change details (RMSNorm, SwiGLU, RoPE, grouped-query attention), not the shape.

<!-- viz L10 -->

## 2. The residual stream

Each sub-layer *adds* its output to x rather than replacing it: $x \leftarrow x + f(x)$. Think of x as a shared **residual stream**, a running state every layer reads from and writes into. Two consequences:

- **Gradients flow.** ∂(x + f(x))/∂x = I + f′(x), so there is always a direct path from the loss to early layers (L02).
- **Layers compose additively.** Each layer can add a small refinement; information written early can be read much later. Interpretability work reads directions in this stream as features.

## 3. Normalisation: LayerNorm and RMSNorm

Normalisation keeps activations at a stable scale. **LayerNorm** normalises each position's vector over its d features:

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

with μ, σ² the mean and variance of that one vector, and γ, β learned per-feature gain and bias. **RMSNorm** skips the mean subtraction and the bias:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac1d\sum_i x_i^2 + \epsilon}}$$

It is cheaper and works as well, so most recent models use it.

**Pre-norm vs post-norm.** The original transformer normalised *after* adding the residual (post-norm). Modern models normalise the *input* to each sub-layer (pre-norm, as in the picture) and leave the residual stream itself un-normalised, which trains much more stably at depth. A final norm is applied before the unembedding.

## 4. Shapes through one block

For batch B, sequence T, model width d, h heads of size d_h = d/h:

| Step | Shape |
|---|---|
| input x | (B, T, d) |
| Q, K, V projections | (B, T, d) each → reshape (B, h, T, d_h) |
| scores QKᵀ/√d_h | (B, h, T, T) |
| weights × V | (B, h, T, d_h) → concat (B, T, d) |
| output projection W_O | (B, T, d) |
| MLP up | (B, T, d_ff) |
| MLP down | (B, T, d) |

## 5. Counting parameters

Per block (standard MLP with d_ff = 4d, ignoring small norm and bias terms):

- attention: W_Q, W_K, W_V, W_O = **4d²**;
- MLP: up d × 4d and down 4d × d = **8d²**;
- total ≈ **12d²** per layer.

Whole model: N ≈ 12·L·d² + V·d (embedding; twice that if the unembedding isn't tied).

Worked example, a 7B-class model (L = 32, d = 4,096, V = 32,000, untied): 12 · 32 · 4,096² = 6.44B, plus 2 · 32,000 · 4,096 = 0.26B, so N ≈ 6.7B.

GPT-2 small (L = 12, d = 768, V = 50,257, tied): 12 · 12 · 768² = 85M + 38.6M embedding ≈ 124M (plus 0.8M learned positions).

## 6. Counting FLOPs and memory

- **Forward pass per token:** ≈ 2N FLOPs (L01), plus attention over the context: 2 · L · T · d for the scores and again for the weighted sum, which matters once T is comparable to 6d.
- **Training per token:** ≈ 6N (forward 2N + backward 4N).
- **Weights in memory:** N × bytes per parameter: 2 bytes in bf16, so a 7B model needs ≈ 14 GB just to load. Training needs much more (L11).

<!-- viz L10/1 -->

## 7. Variants you'll see in model cards

| Feature | What it changes |
|---|---|
| RoPE | relative positions inside attention (L08) |
| SwiGLU, d_ff ≈ 8/3·d | a gated MLP with the same parameters (L05) |
| RMSNorm, pre-norm | cheaper, more stable normalisation |
| GQA (n_kv_heads < n_heads) | a smaller KV cache (L13) |
| Mixture of experts | many MLPs per layer, a few used per token (L14) |
| tied embeddings | input and output matrices shared |

## Check yourself

1. d = 2,048 and L = 24. Roughly how many non-embedding parameters?
   <details><summary>Answer</summary>12 · 24 · 2,048² ≈ 1.21B.</details>
2. What does LayerNorm do that RMSNorm doesn't?
   <details><summary>Answer</summary>It subtracts the mean (re-centres) and has a learned bias β; RMSNorm only rescales by the root-mean-square.</details>
3. Why does pre-norm train more stably than post-norm in deep stacks?
   <details><summary>Answer</summary>The residual stream stays a clean identity path (nothing normalises or rescales it between layers), so gradients reach early layers undiminished; post-norm puts a normalisation on the main path of every layer.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex10_transformer.py`: implement LayerNorm, RMSNorm and a full pre-norm transformer block forward pass, count a config's parameters, and check the result against a reference.

```bash
uv run python docs/learn/tracks/llm/exercises/ex10_transformer.py
```
