"""Layer normalisation: y = scale * (x - mean) / std + shift, per word."""

import numpy as np

from lego.parameter import Parameter


class LayerNorm:
    def __init__(self, width, dtype=np.float32, eps=1e-5):
        self.scale = Parameter.ones((width,), dtype)
        self.shift = Parameter.zeros((width,), dtype)
        self.eps = eps  # avoids dividing by zero when all values are equal

    def parameters(self):
        return {"scale": self.scale, "shift": self.shift}

    def forward(self, x):
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = (centered ** 2).mean(axis=-1, keepdims=True)
        self._std = np.sqrt(variance + self.eps)
        self._normed = centered / self._std
        return self.scale.value * self._normed + self.shift.value

    def backward(self, grad):
        axes = tuple(range(grad.ndim - 1))
        self.scale.grad += (grad * self._normed).sum(axis=axes)
        self.shift.grad += grad.sum(axis=axes)
        # Every input also moves the mean and the std, which gives the two
        # correction terms.
        grad = grad * self.scale.value
        mean_term = grad.mean(axis=-1, keepdims=True)
        std_term = self._normed * (grad * self._normed).mean(axis=-1, keepdims=True)
        return (grad - mean_term - std_term) / self._std
