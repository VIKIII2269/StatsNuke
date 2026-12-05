# L08 · Embeddings and position

> **Goal:** understand token embeddings as learned points in a space where direction carries meaning, why a transformer needs position information at all, and how sinusoidal encodings and rotary embeddings (RoPE) supply it.

## 1. The embedding table

The embedding is a matrix E of shape V × d. Token id i is turned into the vector E[i], its row. Mathematically this is a one-hot vector times E, but implementations just index the row. E is trained like every other weight: tokens used in similar contexts get pushed toward similar vectors, because that lets the rest of the network treat them similarly.

Many models **tie** the input embedding with the output (unembedding) matrix: logits = h · Eᵀ, which scores each vocabulary token by the dot product of the final hidden state with that token's embedding. It saves V·d parameters, a lot for small models.

## 2. Geometry of meaning

In a trained embedding space:

- **similar meanings are close** in cosine similarity (L01);
- some relations are roughly **consistent directions**. The classic word2vec example is king − man + woman ≈ queen: the "gender" offset is similar across pairs, as are country→capital and singular→plural offsets.

Don't over-read it: analogies work for some relations and fail for many, and in a transformer the meaning of a token is mostly built *in context*, layer by layer. But the idea that **features are directions** runs through modern interpretability research.

<!-- viz L08 -->

## 3. Why a transformer needs position

Attention (L09) compares every token with every other via dot products and then takes a weighted average. Shuffle the input tokens and the set of computations is the same, just permuted: attention by itself is **permutation-equivariant**. To the final "." in "the dog chased the cat ." and "the cat chased the dog .", the inputs are the same bag of tokens, so it would compute exactly the same thing. Position must be injected.

## 4. Absolute position: learned or sinusoidal

**Learned absolute embeddings** (GPT-2): a second table P of shape (max_len × d); the input is E[token] + P[position]. Simple, but it can't handle positions beyond max_len.

**Sinusoidal encodings** (the original transformer): fixed vectors where pairs of dimensions oscillate at geometrically spaced frequencies:

$$PE(p, 2i) = \sin\!\left(\frac{p}{10000^{2i/d}}\right),\qquad PE(p, 2i+1) = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$$

Low dimensions spin fast (fine position), high dimensions slowly (coarse position), like the hands of a clock. Because sin and cos of p + k are a rotation of those at p, relative offsets are linear functions of the encodings.

<!-- viz L08/2 -->

## 5. Rotary position embeddings (RoPE)

RoPE (Su et al., 2021), used by most open LLMs, doesn't add anything to the input. Inside every attention layer it **rotates** the query and key vectors by an angle proportional to their position. Split a d-dimensional vector into d/2 pairs; pair i at position m is rotated by angle m·θᵢ with θᵢ = base^(−2i/d), base = 10,000 (often larger for long contexts).

The magic: the dot product of a query at position m and a key at position n depends only on **m − n**:

$$\langle R_m q,\, R_n k\rangle = \langle q,\, R_{n-m} k\rangle$$

because rotations compose and $R_m^\top R_n = R_{n-m}$. Attention scores then naturally encode *relative* distance, which generalises better than absolute positions. Shifting the whole sequence leaves every score unchanged.

<!-- viz L08/1 -->

**Long contexts.** A model trained on 4k-token sequences has never seen the larger rotation angles that position 32,000 produces. Context extension methods rescale the angles: position interpolation squeezes positions into the trained range, and "NTK-aware" or YaRN methods change the base so low frequencies stretch while high frequencies stay sharp, followed by a short fine-tune on long data.

## Check yourself

1. Why is E[i] the same as onehot(i) · E?
   <details><summary>Answer</summary>A one-hot row vector times E selects row i of E.</details>
2. RoPE in 2-D with θ = 0.5 rad per position: q at position 3, k at position 1. By what angle is k effectively rotated relative to q in the score?
   <details><summary>Answer</summary>The score depends on n − m = 1 − 3 = −2 positions: an angle of −1 radian (≈ −57°).</details>
3. Without any position information, can the last position tell "a b c" from "b a c"?
   <details><summary>Answer</summary>No. The final token c attends to the same set {a, b, c} with the same scores in both cases, so its output is identical.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex08_positions.py`: build sinusoidal encodings, apply RoPE to query and key matrices, and verify that the scores depend only on relative position.

```bash
uv run python docs/learn/tracks/llm/exercises/ex08_positions.py
```
