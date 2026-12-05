# L12 · Scaling laws

> **Goal:** understand the empirical laws that let labs predict a model's loss before training it, how to split a compute budget between parameters and data (the "Chinchilla" result), and what the laws do and don't tell you.

## 1. Power laws are straight lines on log-log axes

A power law y = a·x^(−α) becomes log y = log a − α log x: a straight line on log-log axes, with slope −α. Each **doubling** of x multiplies y by the same factor 2^(−α). Researchers found that LLM test loss follows power laws in model size N, data D and compute C over many orders of magnitude, so a few small runs let you extrapolate to a big one.

<!-- viz L12/1 -->

## 2. Compute: C ≈ 6ND

Training FLOPs are about 6 per parameter per token (2 forward, 4 backward, L10):

$$C \approx 6ND$$

For a fixed budget C you face a trade-off: a bigger model trained on fewer tokens, or a smaller model trained on more.

## 3. The Chinchilla law

Hoffmann et al. (2022) fit the loss as a function of both:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

Read it as: loss = what can't be learned + a penalty for a too-small model + a penalty for too little data. A 2024 replication (Besiroglu et al.) refit Chinchilla's own data and got E ≈ 1.82 (the irreducible loss: roughly the entropy of text itself), A ≈ 482, B ≈ 2,085, α ≈ 0.348, β ≈ 0.366. This track uses those values, because the parameters printed in the original paper don't reproduce the paper's own headline result below: a useful reminder to check fitted numbers.

Minimising L subject to 6ND = C gives N and D both growing roughly as √C, and the compute-optimal ratio comes out at about **20 tokens per parameter**:

$$D^{\star} \approx 20\,N^{\star}, \qquad N^{\star} \approx \sqrt{C/120}$$

A 70B model is compute-optimal at about 1.4 trillion tokens. Several earlier models were far larger and trained on far less (175B parameters on 300B tokens is under 2 tokens per parameter): **undertrained** for their compute.

<!-- viz L12 -->

## 4. Why modern models train far past "optimal"

Chinchilla minimises *training* compute for a given loss. But a model is trained once and then served billions of times, and **inference cost scales with N**. So it pays to train a *smaller* model on *much more* data than Chinchilla-optimal (hundreds or even thousands of tokens per parameter): more training compute buys a model that is cheaper to run forever after. The loss keeps improving with D, just with diminishing returns.

## 5. What scaling laws predict, and what they don't

They predict **pre-training loss** (on similar data) remarkably well. They don't directly predict:

- **specific capabilities.** Some benchmark scores rise smoothly; others look like sudden "emergent" jumps, partly an artefact of all-or-nothing metrics (exact match) on a smoothly improving model;
- the effect of **data quality**: better data shifts the whole curve down;
- **post-training** behaviour, or **inference-time compute** (sampling many answers, reasoning longer), which follows scaling trends of its own.

## 6. Running out of data

With D ≈ 20N or much more, frontier runs need tens of trillions of tokens, approaching the amount of good-quality public text. Responses: repeating data for a few epochs (fine up to ~4 epochs, then diminishing), more careful filtering, other modalities, and synthetic data from strong models with verification.

## 7. How labs use the laws

1. Train a ladder of small models (e.g. 10M → 1B parameters) with the same recipe.
2. Fit the loss curve against N, D and C.
3. Extrapolate to choose the size and token count of the big run, and to predict its final loss.
4. During the big run, compare the actual loss with the prediction: a deviation signals a bug.

## Check yourself

1. Using C = 6ND, how many FLOPs does it take to train a 7B model on 2T tokens?
   <details><summary>Answer</summary>6 × 7 × 10⁹ × 2 × 10¹² = 8.4 × 10²² FLOPs.</details>
2. A budget of C = 10²⁴ FLOPs. What are the Chinchilla-optimal N and D?
   <details><summary>Answer</summary>N = √(10²⁴/120) ≈ 9.1 × 10¹⁰ (91B), D = 20N ≈ 1.8 × 10¹² tokens.</details>
3. Loss follows L ∝ C^(−0.05). By what factor must compute grow to cut the reducible loss in half?
   <details><summary>Answer</summary>2^(1/0.05) = 2²⁰ ≈ 10⁶: a million times more compute.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex12_scaling.py`: compute training FLOPs, the Chinchilla loss and the compute-optimal split, and fit a power law by linear regression on log-log data.

```bash
uv run python docs/learn/tracks/llm/exercises/ex12_scaling.py
```
