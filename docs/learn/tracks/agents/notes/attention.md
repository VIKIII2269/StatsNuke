# Attention in one paragraph

Each position emits a query, a key and a value. Scores are query·key / √d_k, a causal mask hides
future positions, softmax turns scores into weights and the output is the weighted sum of values.
Multi-head attention runs several of these in parallel with smaller heads (LLM track L09).
