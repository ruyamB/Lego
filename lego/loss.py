"""Cross-entropy: how surprised the model is by the word that really came next."""

import numpy as np


def cross_entropy(logits, targets):
    """Return the mean of -log p(target) and its gradient with respect to logits."""
    flat = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    rows = np.arange(len(targets))

    # log softmax computed directly, so a tiny probability never becomes log(0).
    shifted = flat - flat.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    total = exp.sum(axis=-1, keepdims=True)
    loss = float((np.log(total[:, 0]) - shifted[rows, targets]).mean())

    # Softmax followed by cross-entropy has a simple gradient: p - 1[target].
    grad = exp / total
    grad[rows, targets] -= 1
    return loss, (grad / len(targets)).reshape(logits.shape)
