# L02 · Derivatives and backpropagation

> **Goal:** understand how a network with billions of parameters learns which way to change each one. You will see derivatives as "sensitivity", the chain rule as multiplying sensitivities along a path, and backpropagation as the chain rule applied efficiently to a computation graph. Then you'll build a tiny autograd engine.

## 1. A derivative is a sensitivity

For f(x), the derivative f′(x) answers: *if I nudge x by a tiny ε, how much does f change?* Approximately f(x + ε) ≈ f(x) + f′(x)·ε.

| f(x) | f′(x) |
|---|---|
| c·x | c |
| x² | 2x |
| eˣ | eˣ |
| ln x | 1/x |
| max(0, x) (ReLU) | 1 if x > 0 else 0 |
| σ(x) = 1/(1 + e⁻ˣ) | σ(x)(1 − σ(x)) |

You can always check a derivative numerically: $\frac{f(x+h) - f(x-h)}{2h}$ with h ≈ 10⁻⁵. This **gradient check** is how autograd libraries are tested.

## 2. Many inputs: the gradient

A loss L(θ₁, …, θ_N) depends on N parameters. The **partial derivative** ∂L/∂θᵢ is the sensitivity to θᵢ with the others held fixed. Stack them into the **gradient** ∇L, an N-vector. It points in the direction of steepest increase, so the update

$$\theta \leftarrow \theta - \eta\,\nabla L(\theta)$$

with a small **learning rate** η goes downhill. This is **gradient descent**. Everything in L03 refines this one line.

<!-- viz L02/1 -->

## 3. The chain rule: sensitivities multiply

If y = g(x) and L = f(y), then

$$\frac{dL}{dx} = \frac{dL}{dy}\cdot\frac{dy}{dx}$$

A nudge in x moves y by (dy/dx) times as much, and every unit of y moves L by dL/dy. When x reaches L along several paths, you **add** the contributions from each path.

Worked example: L = (wx + b − y)² with w = 2, x = 3, b = 1, y = 5. Forward: u = wx = 6, z = u + b = 7, e = z − y = 2, L = e² = 4.
Backward: ∂L/∂e = 2e = 4; ∂L/∂z = 4 (because e = z − y); ∂L/∂b = 4; ∂L/∂u = 4; ∂L/∂w = 4 · x = 12; ∂L/∂x = 4 · w = 8.

## 4. Computation graphs and backpropagation

Any computation is a graph of simple operations. **Backpropagation** computes every partial derivative of one output L in two sweeps:

1. **Forward pass:** compute each node's value, remembering inputs.
2. **Backward pass:** start with ∂L/∂L = 1, then visit nodes in *reverse topological order*. Each node takes its output gradient, multiplies by its **local derivative** with respect to each input, and adds the result into that input's gradient.

<!-- viz L02 -->

Each node needs only its local rule:

| Node | Local backward rule (out.grad flows in) |
|---|---|
| c = a + b | a.grad += c.grad; b.grad += c.grad |
| c = a · b | a.grad += b · c.grad; b.grad += a · c.grad |
| c = relu(a) | a.grad += (a > 0) · c.grad |
| c = exp(a) | a.grad += c · c.grad |
| c = aⁿ | a.grad += n·aⁿ⁻¹ · c.grad |

The `+=` matters: when a value is used twice, both uses contribute.

**Why it's efficient.** The backward pass costs about two forward passes, whatever the number of parameters. Computing each partial derivative separately (or with finite differences) would cost N forward passes. With N = 10⁹ that is the difference between possible and impossible. It's why training costs ≈ **6N FLOPs per token**: 2N forward plus ≈ 4N backward (L12).

## 5. Vectors and matrices: the same rules, in bulk

For a linear layer y = W x (W is m × n) with upstream gradient g = ∂L/∂y:

$$\frac{\partial L}{\partial W} = g\,x^\top,\qquad \frac{\partial L}{\partial x} = W^\top g$$

Check the shapes: g x^T is (m × 1)(1 × n) = m × n, the same shape as W. Shape-checking catches most bugs in hand-written backprop. For a batch X (B × n) the weight gradient sums over examples: Gᵀ X.

## 6. Training memory: why activations matter

Backward needs the inputs of every node, so the forward pass must **store activations**. For a big model this memory, not the weights, often limits batch size. **Activation checkpointing** stores only some activations and recomputes the rest during backward, trading about 33% more compute for much less memory (L11).

## 7. Two classic problems

- **Vanishing gradients.** If each layer's local derivative is below 1 in size, their product shrinks exponentially with depth and early layers stop learning. Sigmoids saturate (σ′ ≤ 0.25), which hurt deep nets.
- **Exploding gradients.** If the factors are above 1, the product blows up. **Gradient clipping** rescales the gradient when its norm exceeds a threshold (L03).

Transformers stay trainable at depth thanks to **residual connections** (y = x + f(x), whose derivative includes a 1, so gradients have a direct path back), normalisation layers and careful initialisation (L05, L10).

## Check yourself

1. f(x) = (3x + 1)². What is f′(2)?
   <details><summary>Answer</summary>Chain rule: 2(3x + 1)·3 = 6(7) = 42.</details>
2. In c = a · b with a = 4, b = −2 and c.grad = 0.5, what are a.grad and b.grad?
   <details><summary>Answer</summary>a.grad = b · c.grad = −1; b.grad = a · c.grad = 2.</details>
3. Why does backprop visit nodes in reverse topological order?
   <details><summary>Answer</summary>A node's gradient is complete only when every node that uses it has passed its contribution back. Reverse topological order guarantees all consumers are processed first.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex02_autograd.py`: build `Value`, a scalar autograd engine (+, ×, power, exp, ReLU, tanh, backward), check it against numerical gradients, and train a one-neuron model with it.

```bash
uv run python docs/learn/tracks/llm/exercises/ex02_autograd.py
```
