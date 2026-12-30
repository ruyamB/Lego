"""One transformer block:

    x = norm(x + dropout(attention(x)))
    x = norm(x + dropout(feed_forward(x)))
"""

import numpy as np

from lego.attention import CausalMultiHeadAttention
from lego.dropout import Dropout
from lego.feedforward import FeedForward
from lego.layernorm import LayerNorm


class TransformerBlock:
    def __init__(self, width, heads, hidden, context, rng, dropout=0.0, dtype=np.float32):
        self.attention = CausalMultiHeadAttention(width, heads, context, rng, dropout, dtype)
        self.norm1 = LayerNorm(width, dtype)
        self.feedforward = FeedForward(width, hidden, rng, dtype)
        self.norm2 = LayerNorm(width, dtype)
        self.dropout1 = Dropout(dropout, rng)
        self.dropout2 = Dropout(dropout, rng)

    def parameters(self):
        return {f"{name}.{key}": parameter
                for name in ("attention", "norm1", "feedforward", "norm2")
                for key, parameter in getattr(self, name).parameters().items()}

    def forward(self, x, training=False):
        x = self.norm1.forward(
            x + self.dropout1.forward(self.attention.forward(x, training), training))
        return self.norm2.forward(
            x + self.dropout2.forward(self.feedforward.forward(x), training))

    def backward(self, grad):
        # The residual "+" sends the gradient down both paths: straight through
        # (the shortcut) and through the layer.
        grad = self.norm2.backward(grad)
        grad = grad + self.feedforward.backward(self.dropout2.backward(grad))
        grad = self.norm1.backward(grad)
        return grad + self.attention.backward(self.dropout1.backward(grad))
