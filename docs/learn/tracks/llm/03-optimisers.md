# L03 · Optimisers: from gradient descent to AdamW

> **Goal:** understand the update rules that actually train LLMs, and why each piece exists: mini-batches, momentum, per-parameter step sizes (Adam), decoupled weight decay (AdamW), learning-rate warmup and decay, and gradient clipping.

## 1. Plain gradient descent and its two failure modes

θ ← θ − η ∇L. With one global learning rate η:

- **Too small:** progress is painfully slow.
- **Too large:** steps overshoot the valley floor and the loss oscillates or diverges.

On a long, narrow valley (an **ill-conditioned** loss, steep across and shallow along) any single η is wrong for one direction: big enough to make progress along the valley means zig-zagging across it. The ratio of the steepest to the shallowest curvature is the **condition number**. For a quadratic with curvature c in one direction, gradient descent is stable only if η < 2/c.

<!-- viz L03 -->

## 2. Stochastic gradients: mini-batches

The true loss is an average over the whole dataset, far too big to compute each step. **Stochastic gradient descent (SGD)** uses the average gradient over a random **mini-batch** of examples. It is an unbiased but noisy estimate; its noise falls like 1/√(batch size). LLM batches are counted in tokens, often millions per step.

## 3. Momentum: a ball rolling downhill

$$v \leftarrow \beta v + g,\qquad \theta \leftarrow \theta - \eta v$$

v is an exponentially weighted sum of past gradients (β ≈ 0.9 keeps roughly the last 10). Components that keep the same sign **accumulate**, speeding travel along the valley floor; components that flip sign (the zig-zag across) **cancel**. Momentum also smooths mini-batch noise.

## 4. Adam: a step size per parameter

Adam (Kingma & Ba, 2015) keeps two running averages per parameter:

$$m \leftarrow \beta_1 m + (1-\beta_1) g \qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

with bias corrections $\hat m = m/(1-\beta_1^t)$ and $\hat v = v/(1-\beta_2^t)$ (both start at 0, so early averages are too small), then

$$\theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

Typical values: β₁ = 0.9, β₂ = 0.95–0.999, ε = 10⁻⁸.

Why it works: $\hat m/\sqrt{\hat v}$ is roughly "average gradient ÷ typical gradient size", a unitless number around ±1. So **every parameter moves about η per step**, whether its raw gradients are tiny (rare embedding rows) or huge. That automatic per-parameter scaling is what makes Adam robust across the very different layers of a transformer.

Cost: Adam stores m and v, two extra numbers per parameter. With mixed precision that is a big part of the ~16 bytes per parameter of training memory (L11).

**Worked first step:** g = 0.2, β₁ = 0.9, β₂ = 0.999. m = 0.02, v = 0.00004; m̂ = 0.02/0.1 = 0.2, v̂ = 0.00004/0.001 = 0.04; step = η · 0.2/0.2 = η. The first step has size η whatever g is.

## 5. Weight decay, done right: AdamW

Weight decay shrinks weights toward 0 each step, a regulariser. Adding λθ to the gradient (L2 regularisation) interacts badly with Adam: the decay gets divided by √v̂ too, so parameters with large gradients are barely regularised. **AdamW** (Loshchilov & Hutter) *decouples* it:

$$\theta \leftarrow \theta - \eta\left(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\right)$$

λ ≈ 0.1 is common for LLMs, usually not applied to biases and normalisation gains.

## 6. Learning-rate schedules: warmup then decay

LLM training changes η over time:

1. **Linear warmup** over the first few hundred to few thousand steps, from ≈ 0 to the peak. Early on, Adam's v estimates are poor and the network is far from sensible, so big steps can blow it up.
2. **Decay** to a small final value (often 10% of peak), most commonly a **cosine** curve:

$$\eta_t = \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\left(1 + \cos\frac{\pi (t - t_w)}{T - t_w}\right)$$

Large steps early cover ground; small steps late settle into a good region with less noise. A variant used in recent practice keeps the rate constant and decays only at the end ("warmup–stable–decay"), which makes it easy to continue training.

<!-- viz L03/1 -->

## 7. Gradient clipping

An occasional batch produces a huge gradient (a loss spike). **Clipping by global norm** rescales the whole gradient if its norm exceeds c (often 1.0):

$$g \leftarrow g\cdot\min\left(1, \frac{c}{\lVert g\rVert}\right)$$

The direction is kept; only the length is capped.

## 8. What a training step really looks like

```python
for step, batch in enumerate(loader):
    lr = schedule(step)  # warmup + cosine
    loss = model(batch).loss  # forward (cross-entropy)
    loss.backward()  # backprop: fills .grad
    clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(lr=lr)  # AdamW update
    optimizer.zero_grad()
```

## Check yourself

1. Gradient descent on f(x) = 5x². For which learning rates does it converge?
   <details><summary>Answer</summary>Curvature f″ = 10, so it is stable for η < 2/10 = 0.2. Each step multiplies x by (1 − 10η).</details>
2. Why does Adam's first step have size ≈ η regardless of the gradient's scale?
   <details><summary>Answer</summary>After bias correction m̂ = g and v̂ = g², so m̂/√v̂ = ±1.</details>
3. What goes wrong if you skip warmup with a large peak learning rate?
   <details><summary>Answer</summary>Early updates are huge relative to a randomly initialised network, and Adam's second-moment estimates are noisy, so training can diverge or spike irrecoverably.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex03_optimisers.py`: implement SGD with momentum, an AdamW step with bias correction, a warmup + cosine schedule and global-norm clipping, then race them on a ravine.

```bash
uv run python docs/learn/tracks/llm/exercises/ex03_optimisers.py
```
