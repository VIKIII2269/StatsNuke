# L06 · Language modelling: counting, then learning

> **Goal:** understand what a language model *is* by building the simplest ones. Count bigrams, turn the counts into probabilities, measure them with cross-entropy, smooth them, and then see that a neural network trained by gradient descent learns the very same thing, before it starts learning things counts can't.

## 1. The task

A language model assigns a probability to every possible next token given the previous ones, $p(x_t \mid x_1,\dots,x_{t-1})$. By the chain rule this defines the probability of any whole text (L04). A good model gives high probability to real text and low probability to nonsense.

## 2. The simplest model: bigrams by counting

Ignore all context except the previous token. Count how often each pair (a, b) appears in a training text, then normalise each row:

$$p(b \mid a) = \frac{\text{count}(a, b)}{\sum_{b'} \text{count}(a, b')}$$

That table *is* the model. Its cross-entropy on text is the average −log p(next | previous). This count-based estimate is exactly the **maximum-likelihood** solution for a bigram model: no other table gives the training text higher probability.

**Generating** is the sampling loop from L00: start from a token, sample the next from its row, repeat.

<!-- viz L06 -->

## 3. The zero-count problem and smoothing

If a pair never appeared in training, its probability is 0 and a single unseen pair in the test text makes the loss infinite. **Add-α (Laplace) smoothing** adds α to every count:

$$p(b\mid a) = \frac{\text{count}(a,b) + \alpha}{\sum_{b'}\text{count}(a,b') + \alpha V}$$

A small α barely changes the frequent pairs but rescues the rare ones. Raising α makes the training loss worse (the model trusts the data less) but can make the held-out loss better, up to a point. That is the bias–variance trade-off in one dial.

## 4. Longer contexts: n-grams and their curse

A trigram model conditions on two previous tokens, a 5-gram on four. Better predictions, but the table has Vⁿ entries: with V = 50,000 a trigram table has 1.25 × 10¹⁴ cells, almost all with zero counts. Counting can't generalise: having seen "the cat sat" says nothing about "the dog sat". Each context is its own island.

## 5. The neural version

Replace the table by a function with parameters. For a bigram: a matrix W of shape V × V of **logits**; for the previous token a, take row a and apply softmax. Train W by gradient descent on cross-entropy. Start from W = 0 (uniform predictions, loss ln V) and the loss falls toward exactly the count-based loss. With enough steps, softmax(W[a]) converges to the count table (with zero counts → logits → −∞ slowly). Gradient descent rediscovers counting.

<!-- viz L06/1 -->

Adding a weight-decay penalty on W pulls logits toward 0, i.e. toward uniform. It is the neural cousin of add-α smoothing.

## 6. Why neural wins: shared representations

Bengio et al. (2003) replaced the giant table with:

1. an **embedding** for each token (a short vector, L08);
2. concatenate the embeddings of the last k tokens;
3. an MLP (L05) → logits over the vocabulary.

Now "cat" and "dog" get similar vectors if they appear in similar contexts, so what is learned about one transfers to the other. Parameters grow linearly with the context length, not exponentially. The transformer keeps this idea and replaces "concatenate a fixed window" with **attention** over the whole context (L09).

## 7. Measuring progress honestly

- Always measure loss on **held-out** text the model never trained on.
- Report it as nats per token, perplexity (e^loss), or bits per character/byte so different tokenisers can be compared (L04).
- A uniform model over V tokens scores ln V. A unigram model (ignoring context entirely) scores the entropy of token frequencies. Every real model should beat both.

## Check yourself

1. "ab" appears 3 times and "ac" once, and nothing else follows "a". What is p(b | a), and with add-1 smoothing over a 4-token vocabulary?
   <details><summary>Answer</summary>3/4 = 0.75; smoothed (3 + 1)/(4 + 4) = 0.5.</details>
2. Why does a count-based model with no smoothing often get infinite test loss?
   <details><summary>Answer</summary>Any test pair unseen in training gets probability 0, and −log 0 = ∞.</details>
3. A neural bigram W starts at all zeros, with V = 27. What is the initial loss?
   <details><summary>Answer</summary>Uniform predictions, so ln 27 = 3.30 nats.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex06_bigram.py`: build a character bigram model from counts with add-α smoothing, compute its train and held-out loss, sample from it, then train a neural bigram by gradient descent and watch it match the counts.

```bash
uv run python docs/learn/tracks/llm/exercises/ex06_bigram.py
```
