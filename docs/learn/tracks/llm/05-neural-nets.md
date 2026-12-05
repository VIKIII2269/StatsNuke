# L05 · Neural networks from scratch

> **Goal:** see a neural network as a stack of simple, differentiable pieces: linear layers and nonlinearities. Understand why nonlinearity is essential, which activations LLMs use (GELU, SwiGLU), and why initialisation scale decides whether a deep network can train at all. Then watch a tiny network learn a curve live.

## 1. A neuron, a layer, a network

A **neuron** computes a weighted sum of its inputs plus a bias, then applies a nonlinear function: $h = \phi(w\cdot x + b)$. A **layer** is many neurons side by side: $h = \phi(Wx + b)$. A **multi-layer perceptron (MLP)** stacks layers:

$$\hat y = W_2\,\phi(W_1 x + b_1) + b_2$$

Every piece is differentiable, so backprop (L02) gives the gradient of the loss with respect to every weight, and an optimiser (L03) improves them.

## 2. Why the nonlinearity is essential

Without φ, two layers collapse into one: $W_2(W_1x) = (W_2W_1)x$, still linear. A stack of any depth could then only draw straight lines (hyperplanes). The nonlinearity lets each hidden unit become a **feature detector** that switches on in part of the input space. A wide enough single hidden layer can approximate any continuous function on a bounded region (the **universal approximation theorem**), and depth does it far more efficiently by reusing features.

Intuition for ReLU networks: each hidden unit adds a "hinge" at the point where its input crosses 0. The output is a **piecewise-linear** function with up to one kink per unit. More units mean more kinks and a better fit.

<!-- viz L05 -->

## 3. The activations you'll meet

| Name | Formula | Notes |
|---|---|---|
| sigmoid | 1/(1 + e⁻ˣ) | squashes to (0, 1); saturates, so gradients vanish |
| tanh | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | zero-centred; also saturates |
| ReLU | max(0, x) | cheap, no saturation for x > 0; "dead" units if always negative |
| GELU | x·Φ(x) | smooth ReLU; Φ is the normal CDF. GPT-2, BERT |
| SiLU / Swish | x·σ(x) | smooth, slightly negative dip |
| SwiGLU | (SiLU(xW) ⊙ xV) W₂ | a *gated* MLP; most modern LLMs |

**Gated linear units (GLU).** SwiGLU computes two projections of the input; one passes through SiLU and *gates* (multiplies elementwise) the other. The gate lets the network choose, per feature, how much signal passes. It costs a third weight matrix, so the hidden size is usually cut to about 8/3 · d instead of 4d to keep the parameter count the same, and it consistently trains a bit better.

<!-- viz L05/1 -->

## 4. The transformer's MLP

Inside every transformer block (L10) each position goes through the same MLP independently:

$$\text{MLP}(x) = W_{\text{down}}\,\phi(W_{\text{up}}\,x)$$

d_model → d_ff (about 4·d_model) → d_model. The MLP holds about **two-thirds of a transformer's parameters**, and research on interpretability suggests much factual knowledge is stored there, as key–value-like patterns: the up-projection detects a pattern, the down-projection writes out an associated direction.

## 5. Initialisation: keep the signal alive

Push a vector through 50 layers. If each layer multiplies its typical size by 1.1, the output is 1.1⁵⁰ ≈ 117× bigger; by 0.9, it is 0.9⁵⁰ ≈ 0.005× smaller. Activations, and therefore gradients, **explode or vanish exponentially with depth**.

For a linear layer with fan-in n and independent weights of variance σ², each output's variance is n·σ²·Var(input). To keep variance constant:

- **Xavier/Glorot** (tanh/linear): σ² = 1/n (or 2/(n_in + n_out));
- **He/Kaiming** (ReLU): σ² = 2/n, because ReLU zeros half the signal.

LLMs typically use a small normal init (std ≈ 0.02) plus **residual connections** and **normalisation** (LayerNorm/RMSNorm, L10). They often also scale down the output projections of each residual branch by 1/√(2·layers) so the residual stream doesn't grow with depth.

<!-- viz L05/2 -->

## 6. Overfitting, briefly

A network with enough parameters can memorise its training data and do badly on new data. Classic remedies are more data, weight decay (L03), dropout and early stopping. LLM pre-training is unusual: each token is seen about once, so the model is usually *under*-fitted and the main lever is scale (L12). Overfitting reappears during fine-tuning on small datasets.

## Check yourself

1. Why can't a 10-layer network with no activation functions learn XOR?
   <details><summary>Answer</summary>Without nonlinearities the 10 layers multiply into a single linear map, and XOR isn't linearly separable.</details>
2. A ReLU layer has fan-in 1,024. What weight standard deviation does He initialisation give?
   <details><summary>Answer</summary>√(2/1024) = 0.0442.</details>
3. With SwiGLU, why is d_ff often 8/3·d instead of 4d?
   <details><summary>Answer</summary>SwiGLU has three weight matrices instead of two; 3 · (8/3) d² = 8d², the same as 2 · 4d², so the parameter count is unchanged.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex05_mlp.py`: implement GELU, a two-layer MLP forward pass and its backward pass by hand in NumPy (checked against finite differences), He initialisation, and train the MLP to fit sin(x).

```bash
uv run python docs/learn/tracks/llm/exercises/ex05_mlp.py
```
