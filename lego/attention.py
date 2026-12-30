"""Causal multi-head self-attention.

    attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Each word asks a question (query), advertises what it holds (key) and carries
content (value). The causal mask stops a word from looking at later words.
"""

import math

import numpy as np

from lego.dropout import Dropout
from lego.functional import softmax, softmax_backward
from lego.linear import Linear


class CausalMultiHeadAttention:
    def __init__(self, width, heads, context, rng, dropout=0.0, dtype=np.float32):
        if width % heads:
            raise ValueError(f"width {width} is not divisible by {heads} heads")
        self.heads = heads
        self.head_width = width // heads
        self.query = Linear(width, width, rng, dtype)
        self.key = Linear(width, width, rng, dtype)
        self.value = Linear(width, width, rng, dtype)
        self.output = Linear(width, width, rng, dtype)
        self.dropout = Dropout(dropout, rng)
        # True above the diagonal: the positions each word must not see.
        self.future = np.triu(np.ones((context, context), dtype=bool), k=1)

    def parameters(self):
        return {f"{name}.{key}": parameter
                for name in ("query", "key", "value", "output")
                for key, parameter in getattr(self, name).parameters().items()}

    def _split_heads(self, x):
        """(batch, time, width) -> (batch, heads, time, head_width)"""
        batch, time, _ = x.shape
        return x.reshape(batch, time, self.heads, self.head_width).transpose(0, 2, 1, 3)

    def _merge_heads(self, x):
        """(batch, heads, time, head_width) -> (batch, time, width)"""
        batch, heads, time, head_width = x.shape
        return x.transpose(0, 2, 1, 3).reshape(batch, time, heads * head_width)

    def forward(self, x, training=False):
        time = x.shape[1]
        q = self._split_heads(self.query.forward(x))
        k = self._split_heads(self.key.forward(x))
        v = self._split_heads(self.value.forward(x))

        scores = q @ k.swapaxes(-1, -2) / math.sqrt(self.head_width)
        # A score of -inf becomes a probability of exactly 0 after softmax.
        scores = np.where(self.future[:time, :time], -np.inf, scores).astype(x.dtype)
        attention = softmax(scores)
        dropped = self.dropout.forward(attention, training)

        self._q, self._k, self._v = q, k, v
        self._attention, self._dropped = attention, dropped
        return self.output.forward(self._merge_heads(dropped @ v))

    def backward(self, grad):
        grad = self._split_heads(self.output.backward(grad))

        grad_v = self._dropped.swapaxes(-1, -2) @ grad
        grad_attention = self.dropout.backward(grad @ self._v.swapaxes(-1, -2))
        # Masked positions have probability 0, so their score gradient is 0 too.
        grad_scores = softmax_backward(self._attention, grad_attention)
        grad_scores = grad_scores / math.sqrt(self.head_width)
        grad_q = grad_scores @ self._k
        grad_k = grad_scores.swapaxes(-1, -2) @ self._q

        # x feeds all three projections, so its gradients add up.
        return (self.query.backward(self._merge_heads(grad_q))
                + self.key.backward(self._merge_heads(grad_k))
                + self.value.backward(self._merge_heads(grad_v)))
