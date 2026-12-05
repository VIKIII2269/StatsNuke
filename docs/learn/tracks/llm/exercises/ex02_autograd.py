"""Exercise L02: a scalar autograd engine (in the spirit of micrograd).

Run: uv run python docs/learn/tracks/llm/exercises/ex02_autograd.py

Fill in the backward rules marked TODO inside ``Value``, then ``backward`` (topological sort +
reverse sweep) and ``train_neuron``. The checks compare your gradients with finite differences.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from _check import close, run, task


# ------------------------------------------------------------------ your tasks
class Value:
    """A scalar that remembers how it was computed, so gradients can flow back through it."""

    def __init__(self, data: float, parents: tuple[Value, ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._backward: Callable[[], None] = lambda: None

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        """TODO: d(out)/d(self) = other, d(out)/d(other) = self."""
        raise NotImplementedError

    def __pow__(self, k: float) -> Value:
        """TODO: d(xᵏ)/dx = k·xᵏ⁻¹ (k is a plain number)."""
        raise NotImplementedError

    def exp(self) -> Value:
        """TODO: d(eˣ)/dx = eˣ."""
        raise NotImplementedError

    def relu(self) -> Value:
        """TODO: max(0, x); derivative 1 if x > 0 else 0."""
        raise NotImplementedError

    def tanh(self) -> Value:
        """TODO: derivative 1 − tanh²."""
        raise NotImplementedError

    def backward(self) -> None:
        """TODO: topologically sort the graph that produced self, set self.grad = 1, then call
        every node's _backward in reverse topological order."""
        raise NotImplementedError

    # conveniences built from the primitives above
    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other if isinstance(other, Value) else -other)

    def __truediv__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return self * other**-1

    def __radd__(self, other: float) -> Value:
        return self + other

    def __rmul__(self, other: float) -> Value:
        return self * other


def train_neuron(steps: int = 200, lr: float = 0.1) -> tuple[float, float, float]:
    """Fit y = tanh(w·x + b) to the points below with plain gradient descent on the mean squared
    error, starting from w = b = 0. Return (w, b, final loss)."""
    raise NotImplementedError


XS = [-2.0, -1.0, 0.0, 1.0, 2.0]
YS = [-0.9, -0.6, 0.1, 0.7, 0.95]


# ------------------------------------------------------------------ checks
def _numeric(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    return (f(x + h) - f(x - h)) / (2 * h)


@task("multiply and add")
def _() -> None:
    a, b = Value(4.0), Value(-2.0)
    c = a * b + a
    c.backward()
    close([a.grad, b.grad], [-2 + 1, 4])


@task("power, exp, relu, tanh")
def _() -> None:
    for fn, ref in [
        (lambda v: v**3, lambda x: x**3),
        (lambda v: v.exp(), math.exp),
        (lambda v: v.relu() * 2, lambda x: 2 * max(0.0, x)),
        (lambda v: v.tanh(), math.tanh),
    ]:
        for x0 in (-0.7, 0.4, 1.3):
            v = Value(x0)
            fn(v).backward()
            close(v.grad, _numeric(ref, x0), tol=1e-5)


@task("a value used twice")
def _() -> None:
    x = Value(3.0)
    y = x * x + x  # dy/dx = 2x + 1 = 7
    y.backward()
    close(x.grad, 7)


@task("the lesson's worked example")
def _() -> None:
    w, x, b, y = Value(2.0), Value(3.0), Value(1.0), Value(5.0)
    loss = (w * x + b - y) ** 2
    loss.backward()
    close([loss.data, w.grad, x.grad, b.grad], [4, 12, 8, 4])


@task("train a neuron")
def _() -> None:
    w, b, loss = train_neuron()
    assert loss < 0.01, f"loss {loss:.4f} should fall below 0.01"
    assert 0.6 < w < 1.5, w


run(globals())
