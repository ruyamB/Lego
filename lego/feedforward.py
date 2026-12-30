"""Feed forward: two linear layers with ReLU between, applied to each word alone."""

import numpy as np

from lego.functional import relu, relu_backward
from lego.linear import Linear


class FeedForward:
    def __init__(self, width, hidden, rng, dtype=np.float32):
        self.expand = Linear(width, hidden, rng, dtype)
        self.contract = Linear(hidden, width, rng, dtype)

    def parameters(self):
        return {f"{name}.{key}": parameter
                for name in ("expand", "contract")
                for key, parameter in getattr(self, name).parameters().items()}

    def forward(self, x):
        self._hidden = self.expand.forward(x)
        return self.contract.forward(relu(self._hidden))

    def backward(self, grad):
        grad = self.contract.backward(grad)
        return self.expand.backward(relu_backward(self._hidden, grad))
