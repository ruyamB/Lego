"""Token and position embeddings.

Every layer in Lego follows the same contract: forward() stores what the
backward pass needs, and backward() takes the gradient of the loss with respect
to the output, adds to each parameter's grad, and returns the gradient with
respect to the input.
"""

import numpy as np

from lego.parameter import Parameter


class Embedding:
    """Adds a learned vector for each word to a learned vector for its position."""

    def __init__(self, vocab_size, context, width, rng, dtype=np.float32):
        self.token = Parameter.normal((vocab_size, width), rng, dtype)
        self.position = Parameter.normal((context, width), rng, dtype)

    def parameters(self):
        return {"token": self.token, "position": self.position}

    def forward(self, ids):
        """(batch, time) word ids -> (batch, time, width)."""
        time = ids.shape[1]
        context = self.position.value.shape[0]
        if time > context:
            raise ValueError(f"sequence of {time} words exceeds context of {context}")
        self._ids = ids
        return self.token.value[ids] + self.position.value[:time]

    def backward(self, grad):
        # add.at accumulates correctly when a word appears more than once.
        np.add.at(self.token.grad, self._ids, grad)
        self.position.grad[: grad.shape[1]] += grad.sum(axis=0)
        # Word ids are integers, so there is no input gradient to return.
