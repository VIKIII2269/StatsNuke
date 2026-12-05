# L01 · Vectors and matrices: the language of neural nets

> **Goal:** be fluent with the three operations an LLM does billions of times: the dot product, the matrix–vector product and the matrix–matrix product. Know what each *means* geometrically, how shapes must line up, and how much each one costs.

## 1. Vectors are lists of numbers that live in space

A vector $x = (x_1, \dots, x_d)$ is a list of d numbers. Picture it as an arrow from the origin to a point in d-dimensional space. In an LLM every token becomes a vector of d_model numbers (768, 4,096, …), and "meaning" lives in *directions* in that space.

- **Length (norm):** $\lVert x\rVert = \sqrt{x_1^2 + \dots + x_d^2}$.
- **Adding** vectors adds arrows tip to tail; **scaling** stretches an arrow.

## 2. The dot product: how aligned are two vectors?

$$a\cdot b = \sum_i a_i b_i = \lVert a\rVert\,\lVert b\rVert \cos\theta$$

The first form is how you compute it; the second is what it *means*. θ is the angle between the arrows:

- pointing the same way: cos θ = 1, a large positive dot product;
- at right angles (**orthogonal**): cos θ = 0, dot product 0;
- opposite: cos θ = −1, large negative.

**Cosine similarity** divides out the lengths: $\cos\theta = \frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}$, a number in [−1, 1]. Embedding search (L16) uses it.

**Projection.** The component of a along b is $\frac{a\cdot b}{\lVert b\rVert^2} b$: the shadow a casts on b's line. Attention (L09) is essentially "score every key by its dot product with the query".

<!-- viz L01 -->

Worked example: a = (3, 1), b = (1, 2). a·b = 3 + 2 = 5. ‖a‖ = √10, ‖b‖ = √5, so cos θ = 5/√50 = 0.707 and θ = 45°.

## 3. Matrices are functions that move space

An m × n matrix W (m rows, n columns) maps an n-vector x to an m-vector y = Wx, where

$$y_i = \sum_j W_{ij} x_j = (\text{row } i \text{ of } W)\cdot x$$

So each output is a dot product of a row with the input: **every row is a detector**, scoring how much x points in that row's direction. A linear layer in a neural net is exactly this, plus a bias: y = Wx + b.

Geometrically a 2 × 2 matrix stretches, rotates, shears or flips the plane; straight grid lines stay straight and the origin stays put. The **determinant** says how areas scale (a negative determinant flips orientation; 0 squashes the plane onto a line).

<!-- viz L01/1 -->

## 4. Matrix multiplication: composing maps, and shapes

For A (m × n) and B (n × p), C = AB is m × p with

$$C_{ik} = \sum_j A_{ij} B_{jk}$$

The **inner dimensions must match** (n and n), and they disappear. A trick to check any expression: write shapes under it. For a batch of T tokens each of size d, stacked as rows of X (T × d), a linear layer W of shape (d × d_ff) gives X W: (T × d)(d × d_ff) = (T × d_ff).

Matrix multiplication is **associative**, (AB)C = A(BC), but **not commutative**: AB ≠ BA in general.

**Transpose** swaps rows and columns: (Aᵀ)_ij = A_ji, and (AB)ᵀ = BᵀAᵀ. Attention scores are Q Kᵀ: (T × d)(d × T) = (T × T), every query dotted with every key.

<!-- viz L01/2 -->

## 5. Cost: counting FLOPs

Each output entry of an (m × n)(n × p) product needs n multiplies and n adds, so the product costs about **2mnp floating-point operations (FLOPs)**. This one formula drives most compute estimates in this track:

- a d × d linear layer applied to one token: 2d² FLOPs;
- the same layer on T tokens: 2Td²;
- a whole model with N parameters, one token forward: about **2N FLOPs** (each weight is used once in one multiply-add).

GPUs are fast because they do many such multiply-adds in parallel; a modern accelerator does around 10¹⁵ FLOP/s in 16-bit precision.

## 6. Broadcasting and batches

Deep-learning code always processes many examples at once. Tensors carry extra leading dimensions: X of shape (B, T, d) is B sequences of T tokens of size d. `X @ W` with W (d, d_ff) applies the same W to every token of every sequence: result (B, T, d_ff). NumPy and PyTorch **broadcast**: dimensions are compared from the right, and a size-1 or missing dimension stretches to match (StatsNuke module 01 has a broadcasting lab).

## 7. Three facts you'll reuse

1. **Random high-dimensional vectors are nearly orthogonal.** Two random d-vectors with independent unit-variance entries have dot product with mean 0 and standard deviation √d, while each has length about √d, so cos θ ≈ ±1/√d. In 4,096 dimensions there is room for a huge number of almost-independent directions, which helps explain how models pack in so many features.
2. **The dot product grows with d.** That's why attention divides by √d (L09).
3. **Low rank means cheap.** If W = BA with B (m × r) and A (r × n), r ≪ m, n, then W has m·n entries but only r(m + n) free numbers. LoRA fine-tuning uses this (L14).

## Check yourself

1. a = (2, 0, 1), b = (1, 3, −2). What is a·b, and are they orthogonal?
   <details><summary>Answer</summary>2 + 0 − 2 = 0, so yes: orthogonal.</details>
2. X is (32, 128, 512) and W is (512, 2048). What is the shape of X @ W, and roughly how many FLOPs?
   <details><summary>Answer</summary>(32, 128, 2048). FLOPs ≈ 2 · (32·128) · 512 · 2048 ≈ 8.6 × 10⁹.</details>
3. Why does a model with N parameters need about 2N FLOPs per token in a forward pass?
   <details><summary>Answer</summary>Almost every parameter is a weight in some matrix–vector product and takes part in exactly one multiply and one add per token.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex01_linear_algebra.py`: implement the dot product, cosine similarity, projection, a matmul from loops (and check it against `@`), a shape checker and a FLOP counter.

```bash
uv run python docs/learn/tracks/llm/exercises/ex01_linear_algebra.py
```
