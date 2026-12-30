"""The full model: embeddings, a stack of blocks, and the output layer."""

from dataclasses import dataclass

import numpy as np

from lego.block import TransformerBlock
from lego.dropout import Dropout
from lego.embedding import Embedding


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 32
    width: int = 128
    heads: int = 4
    blocks: int = 2
    hidden: int = 512
    dropout: float = 0.1


class Lego:
    def __init__(self, config, rng, dtype=np.float32):
        self.config = config
        self.embedding = Embedding(config.vocab_size, config.context, config.width, rng, dtype)
        self.dropout = Dropout(config.dropout, rng)
        self.blocks = [
            TransformerBlock(config.width, config.heads, config.hidden, config.context,
                             rng, config.dropout, dtype)
            for _ in range(config.blocks)
        ]

    def parameters(self):
        named = {f"embedding.{key}": p for key, p in self.embedding.parameters().items()}
        for i, block in enumerate(self.blocks):
            named.update({f"block{i}.{key}": p for key, p in block.parameters().items()})
        return named

    def forward(self, ids, training=False):
        """(batch, time) word ids -> (batch, time, vocab_size) scores."""
        x = self.dropout.forward(self.embedding.forward(ids), training)
        for block in self.blocks:
            x = block.forward(x, training)
        self._final = x.reshape(-1, x.shape[-1])
        # The output layer reuses the token embedding as its weights, as in GPT:
        # a word scores high when its vector points the same way as x.
        # One flat matrix product is faster than one per sentence.
        scores = self._final @ self.embedding.token.value.T
        return scores.reshape(*ids.shape, -1)

    def backward(self, grad):
        flat_grad = grad.reshape(-1, grad.shape[-1])
        token = self.embedding.token
        token.grad += flat_grad.T @ self._final  # the embedding adds its own share below

        grad = (flat_grad @ token.value).reshape(*grad.shape[:-1], -1)
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        self.embedding.backward(self.dropout.backward(grad))
