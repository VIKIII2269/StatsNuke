# L09 · Attention

> **Goal:** understand self-attention completely: queries, keys and values; the scaled dot-product formula; the causal mask; why scores are divided by √d_k; and what attention heads actually learn to do. Then implement it.

## 1. The problem attention solves

To predict the next token, a position needs information from earlier positions, but *which* ones depends on the content. In "The animal didn't cross the street because **it** was too tired", "it" needs "animal". Attention lets every position **look up** relevant earlier positions and pull information from them, with a lookup that is soft, learned and differentiable.

## 2. Queries, keys, values: a soft dictionary

Each position's vector x is projected three ways by learned matrices:

- **query** q = x W_Q: "what am I looking for?"
- **key** k = x W_K: "what do I contain?" (what I can be found by)
- **value** v = x W_V: "what do I hand over if I'm picked?"

Position i scores every position j by how well its query matches j's key, $s_{ij} = q_i\cdot k_j$, turns the scores into weights with softmax, and outputs the weighted average of the values:

$$\text{out}_i = \sum_j \text{softmax}_j(s_{ij})\, v_j$$

Like a dictionary lookup where every key matches a little, and the best matches dominate.

## 3. The formula, in matrix form

Stack all T positions into matrices Q, K, V of shape (T × d_k):

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

- QKᵀ is (T × T): every query dotted with every key.
- M is the **mask**: 0 where attention is allowed, −∞ where it isn't.
- Softmax is taken along each row, so each row of weights sums to 1.
- Multiplying by V (T × d_v) gives one output vector per position.

<!-- viz L09 -->

## 4. The causal mask

A language model must not peek at the future: position i may attend only to positions j ≤ i. Setting $M_{ij} = -\infty$ for j > i makes those weights exactly 0 after softmax (e^−∞ = 0). The mask is lower-triangular.

This is what lets training be parallel: one forward pass over a sequence of T tokens produces T next-token predictions at once, each seeing only its own past, so every position contributes a loss term. (Encoder models like BERT use no causal mask, because they aren't generating.)

## 5. Why divide by √d_k

If the components of q and k are independent with mean 0 and variance 1, then $q\cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance d_k. With d_k = 128 the scores have standard deviation ≈ 11. Softmax of numbers that spread out is nearly one-hot: one weight ≈ 1, the rest ≈ 0. That **saturated** softmax has almost zero gradient, so learning stalls. Dividing by √d_k brings the variance back to 1, whatever the head size.

<!-- viz L09/1 -->

## 6. Multi-head attention

One attention pattern per layer is limiting: a token may need the subject for one purpose and the previous token for another. **Multi-head attention** runs h attention operations in parallel, each with its own W_Q, W_K, W_V projecting to d_k = d_model / h dimensions, then concatenates the h outputs and mixes them with an output matrix W_O (d_model × d_model). The cost is about the same as one big head, but the heads can specialise.

Parameter count per layer: W_Q, W_K, W_V, W_O are each d × d, so **4d²**.

## 7. What heads learn

Interpretability research has found recurring head types:

- **previous-token heads:** attend to position i − 1;
- **induction heads:** find an earlier occurrence of the current token and copy what came *after* it ("Harry Potter … Harry → Potter"). They appear suddenly during training and are linked to in-context learning;
- **positional and syntactic heads:** attend to the subject of a verb, the opening bracket, the start of the sentence;
- **attention sinks:** many heads park unused attention on the first token, a learned no-op.

## 8. The cost of attention

QKᵀ costs 2·T²·d FLOPs per layer and the T × T weight matrix takes T² memory. Doubling the context quadruples it. For short contexts the MLPs dominate the compute; for long ones attention does. FlashAttention (L14) computes exactly the same result without ever storing the T × T matrix, and the KV cache (L13) avoids recomputing keys and values during generation.

**Grouped-query attention (GQA)** lets several query heads share one key/value head, shrinking the KV cache several-fold with little quality loss; most recent models use it.

## Check yourself

1. Scores for one query over three keys are (2, 0, −∞). What are the attention weights?
   <details><summary>Answer</summary>softmax(2, 0, −∞) = (e²/(e² + 1), 1/(e² + 1), 0) = (0.881, 0.119, 0).</details>
2. d_k = 64 and q, k have independent unit-variance entries. What is the standard deviation of q·k before and after scaling?
   <details><summary>Answer</summary>√64 = 8 before; 8/√64 = 1 after.</details>
3. Why can a whole training sequence be processed in one parallel pass?
   <details><summary>Answer</summary>The causal mask means each position's output depends only on earlier positions, so all T next-token predictions can be computed at once without leaking the answers.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex09_attention.py`: implement the causal mask, scaled dot-product attention and multi-head attention in NumPy, and verify that future tokens can't influence the past.

```bash
uv run python docs/learn/tracks/llm/exercises/ex09_attention.py
```
