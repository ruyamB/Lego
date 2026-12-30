"""Softmax and ReLU, with their backward passes."""

import numpy as np


def softmax(z):
    """softmax(z)_i = e^(z_i) / sum_j e^(z_j), over the last axis.

    Subtracting the largest value first leaves the result unchanged, because the
    shift cancels between top and bottom, and keeps e^z from overflowing.
    """
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def softmax_backward(probs, grad):
    """Gradient with respect to z, given softmax's output and its gradient.

    d p_i / d z_j = p_i * (1[i = j] - p_j), which reduces to the line below.
    """
    return probs * (grad - (grad * probs).sum(axis=-1, keepdims=True))


def relu(x):
    """max(0, x)"""
    return np.maximum(x, 0)


def relu_backward(x, grad):
    """The gradient passes through only where the input was positive."""
    return grad * (x > 0)
