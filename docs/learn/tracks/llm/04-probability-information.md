# L04 · Probability and information: softmax, cross-entropy, perplexity

> **Goal:** master the few formulas that connect an LLM's outputs to its training signal: softmax and temperature, entropy, cross-entropy, KL divergence and perplexity. Know what each measures in plain words and how to compute it stably.

## 1. Softmax: scores to probabilities

The model emits **logits** z₁ … z_V, any real numbers. Softmax turns them into a probability distribution:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

- Exponentiating makes everything positive; dividing makes them sum to 1.
- Only **differences** between logits matter: adding the same constant to every zᵢ changes nothing.
- A logit gap of Δ means a probability ratio of e^Δ. A token 2.3 logits ahead is 10× as likely.

**Stability.** e^z overflows for z ≈ 89 in 32-bit floats. Because adding a constant changes nothing, subtract the maximum first: softmax(z) = softmax(z − max z). Every real implementation does this.

## 2. Temperature

Divide the logits by T before softmax: pᵢ ∝ e^{zᵢ/T}.

- T → 0: all mass on the top token (**greedy**).
- T = 1: the model's own distribution.
- T > 1: flatter, more random, more surprising and more errors.

<!-- viz L04 -->

## 3. Entropy: how uncertain is a distribution?

$$H(p) = -\sum_i p_i \log p_i$$

It is the average **surprise**, where the surprise of an outcome with probability p is −log p. Units: **bits** with log₂, **nats** with ln (ML code uses nats). A fair coin has 1 bit; a uniform choice among V options has log V; a certain outcome has 0.

## 4. Cross-entropy: the training loss

If the truth is distribution q and the model predicts p, the cross-entropy is

$$H(q, p) = -\sum_i q_i \log p_i$$

the average surprise when you *expect* p but outcomes come from q. For next-token training the target is a single actual token y (q puts all its mass on y), so the loss at one position is just

$$\ell = -\log p_y$$

and the training loss is its average over all positions in the batch. Lower is better; 0 only if the model is certain and right.

The gradient with respect to the logits is beautifully simple:

$$\frac{\partial \ell}{\partial z_i} = p_i - \mathbb{1}[i=y]$$

push the true token's logit up by (1 − p_y), push every other logit down by its probability. Computing log-softmax directly (z_y − logsumexp(z)) is stabler than log(softmax(z)).

## 5. KL divergence: the gap between two distributions

$$\mathrm{KL}(q\,\|\,p) = \sum_i q_i \log\frac{q_i}{p_i} = H(q,p) - H(q) \;\ge 0$$

It is the **extra** surprise from using p when the truth is q. It is 0 only when p = q, and it is **not symmetric**: KL(q‖p) punishes p for putting low probability where q has mass; KL(p‖q) punishes the reverse. Since H(q) of real text is fixed, minimising cross-entropy is minimising KL to the data. KL also appears in RLHF, as a leash that keeps a fine-tuned model close to its reference (L15), and in distillation.

<!-- viz L04/1 -->

## 6. Perplexity

$$\text{PPL} = e^{\text{mean cross-entropy (nats)}}$$

It reads as the **effective number of equally likely choices** the model is torn between. A uniform model over a 50,000-token vocabulary has loss ln 50,000 = 10.8 and perplexity 50,000. A good LLM on ordinary text has a loss of 1.5–2.5 nats per token, a perplexity of roughly 5–12.

Perplexity depends on the tokeniser: a model with bigger tokens makes fewer, harder predictions. Compare models only on the same tokenisation, or convert to **bits per byte** (total nats ÷ ln 2 ÷ number of bytes of text).

## 7. Sampling and likelihood of a whole sequence

The probability of a sequence is the product of the next-token probabilities (the chain rule of probability):

$$p(x_1,\dots,x_n) = \prod_t p(x_t \mid x_{<t})$$

so its log-probability is the sum of per-token log-probs. Products of thousands of numbers below 1 underflow, which is why everything is done in log space.

## Check yourself

1. Logits (2, 1, 0). What are the softmax probabilities?
   <details><summary>Answer</summary>e² : e¹ : e⁰ = 7.389 : 2.718 : 1, total 11.107, so (0.665, 0.245, 0.090).</details>
2. The model gives the right token probability 0.05. What is the loss in nats, and in bits?
   <details><summary>Answer</summary>−ln 0.05 = 3.00 nats; ÷ ln 2 = 4.32 bits.</details>
3. A model's average loss is 2.0 nats per token. What is its perplexity?
   <details><summary>Answer</summary>e² = 7.39.</details>
4. Why is KL(q‖p) ≥ 0?
   <details><summary>Answer</summary>By Jensen's inequality on the concave log: Σ q log(p/q) ≤ log Σ q (p/q) = log Σ p ≤ log 1 = 0.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex04_information.py`: write stable softmax and log-softmax, cross-entropy and its gradient, entropy, KL and perplexity.

```bash
uv run python docs/learn/tracks/llm/exercises/ex04_information.py
```
