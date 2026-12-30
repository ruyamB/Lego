"""Fully connected layer: y = x W + b."""

import numpy as np

from lego.parameter import Parameter


class Linear:
    def __init__(self, inputs, outputs, rng, dtype=np.float32):
        self.weight = Parameter.normal((inputs, outputs), rng, dtype)
        self.bias = Parameter.zeros((outputs,), dtype)

    def parameters(self):
        return {"weight": self.weight, "bias": self.bias}

    def forward(self, x):
        self._x = x
        return x @ self.weight.value + self.bias.value

    def backward(self, grad):
        flat_x = self._x.reshape(-1, self._x.shape[-1])
        flat_grad = grad.reshape(-1, grad.shape[-1])
        self.weight.grad += flat_x.T @ flat_grad
        self.bias.grad += flat_grad.sum(axis=0)
        return grad @ self.weight.value.T
